"""Fine-tuned BERT headline classifier (Phase 1)."""
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .config import MAX_LEN
from .preprocessing import clean_text


class TextClassifier:
    def __init__(self, source: str, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(source)
        self.model = AutoModelForSequenceClassification.from_pretrained(source).to(self.device).eval()

    @torch.no_grad()
    def prob_fake(self, headlines: list[str]) -> list[float]:
        """Probability that each headline is FAKE (label 1)."""
        texts = [clean_text(h) for h in headlines]
        enc = self.tokenizer(texts, truncation=True, padding=True, max_length=MAX_LEN,
                             return_tensors="pt").to(self.device)
        probs = torch.softmax(self.model(**enc).logits.float(), dim=-1)[:, 1]
        return probs.cpu().tolist()
