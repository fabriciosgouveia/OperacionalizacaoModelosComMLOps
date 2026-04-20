.PHONY: setup data train api

setup:
    pip install -r requirements.txt

data:
    python src/data/make_dataset.py

train:
    python src/models/train.py

api:
    python src/api/app.py