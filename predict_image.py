"""ResQOne image classifier with Stage-1 Real vs. Fake (CLIP zero-shot) gate."""
import sys, io, time, json, urllib.request
import numpy as np, joblib, torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

REAL_PROMPTS = [
    "a real-life photograph taken with a smartphone or camera",
    "a raw candid photo of a real-world street or outdoor scene",
    "a real documentary news photograph of an incident",
]

FAKE_PROMPTS = [
    "a cartoon, clipart, vector graphic, or flat illustration",
    "a drawing, sketch, logo, icon, or sticker on a plain background",
    "a 3D render, video game screenshot, or digital artwork",
    "an AI-generated fake image or synthetic graphic",
]

class ImagePredictor:
    def __init__(self, joblib_path="image_clf_clip_lr.joblib", review_below=0.5, real_threshold=0.55):
        art = joblib.load(joblib_path)
        self.clf, self.clip_name = art["model"], art["clip"]
        self.review_below = review_below
        self.real_threshold = real_threshold
        self.version = f"image_clip_lr_{self.clip_name.split('/')[-1]}_C{art['C']}"
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.clip = CLIPModel.from_pretrained(self.clip_name).to(self.dev).eval()
        self.proc = CLIPProcessor.from_pretrained(self.clip_name)

        # Pre-compute normalized text embeddings for Stage-1 authenticity gate once at startup
        all_prompts = REAL_PROMPTS + FAKE_PROMPTS
        with torch.no_grad():
            t_in = self.proc(text=all_prompts, return_tensors="pt", padding=True).to(self.dev)
            t_out = self.clip.text_model(
                input_ids=t_in["input_ids"],
                attention_mask=t_in["attention_mask"]
            ).pooler_output
            t_emb = self.clip.text_projection(t_out)
            self.gate_text_emb = t_emb / t_emb.norm(dim=-1, keepdim=True)
            self.n_real = len(REAL_PROMPTS)

    @staticmethod
    def _load(s):
        if str(s).startswith("http"):
            req = urllib.request.Request(s, headers={"User-Agent": "Mozilla/5.0"})
            return Image.open(io.BytesIO(urllib.request.urlopen(req, timeout=20).read())).convert("RGB")
        return Image.open(s).convert("RGB")

    def _check_authenticity(self, img_emb_tensor: torch.Tensor) -> tuple[bool, float]:
        """Returns (is_real, real_confidence) using CLIP zero-shot similarity."""
        with torch.no_grad():
            logit_scale = self.clip.logit_scale.exp()
            logits = (img_emb_tensor @ self.gate_text_emb.T) * logit_scale
            probs = logits.softmax(dim=-1)[0]
            real_prob = float(probs[:self.n_real].sum().item())
        return (real_prob >= self.real_threshold), round(real_prob, 4)

    def predict(self, src):
        im = src.convert("RGB") if isinstance(src, Image.Image) else self._load(src)
        with torch.no_grad():
            x = self.proc(images=[im], return_tensors="pt").to(self.dev)
            e_t = self.clip.visual_projection(self.clip.vision_model(pixel_values=x["pixel_values"]).pooler_output)
            e_t = e_t / e_t.norm(dim=-1, keepdim=True)

        # Stage 1: Real vs. Fake gate
        is_real, real_conf = self._check_authenticity(e_t)
        ts = time.strftime("%Y-%m-%dT%H:%M:%S")

        if not is_real:
            return {
                "is_real": False,
                "real_confidence": real_conf,
                "label": "not_real_image",
                "confidence": round(1.0 - real_conf, 4),
                "needs_human_review": True,
                "probabilities": {},
                "model_version": self.version,
                "timestamp": ts,
            }

        # Stage 2: Incident classification
        e_np = e_t.cpu().numpy()
        p = self.clf.predict_proba(e_np)[0]
        o = np.argsort(-p)
        return {
            "is_real": True,
            "real_confidence": real_conf,
            "label": str(self.clf.classes_[o[0]]),
            "confidence": round(float(p[o[0]]), 4),
            "needs_human_review": bool(p[o[0]] < self.review_below),
            "probabilities": {str(self.clf.classes_[i]): round(float(p[i]), 4) for i in o},
            "model_version": self.version,
            "timestamp": ts,
        }