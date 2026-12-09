--- / title: ResQOne AI / sdk: docker / app_port: 7860 / ---
# ResQOne AI service
Image incident classifier (CLIP + logistic regression). Decision support: low-confidence results are flagged for human review.
Set the API_KEYS environment variable, run: uvicorn main:app --reload, then open /docs.
