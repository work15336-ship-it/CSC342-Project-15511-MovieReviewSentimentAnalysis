"""Central project configuration for CineSentiment AI (TXT-01)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDENT = "Imad Ali Shah"
REGISTRATION = "15511"
PROJECT_ID = "TXT-01"
PROJECT_TITLE = "Movie Review Sentiment Analysis"
APP_NAME = "CineSentiment AI"
COURSE = "CSC-342(L): Artificial Neural Networks and Deep Learning"
UNIVERSITY = "City University of Science and Information Technology, Peshawar"
DEPARTMENT = "Computer Science"
PROGRAM = "BS Artificial Intelligence"
INSTRUCTOR = "Muhammad Salman"
PRESENTATION_DATE = "Wednesday, 30 December 2026"
REPOSITORY_NAME = "CSC342-Project-15511-MovieReviewSentimentAnalysis"
DATASET_URL = "https://ai.stanford.edu/~amaas/data/sentiment/"
DATASET_ARCHIVE_URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
# SHA-256 of the archive actually downloaded and used for the final run.
DATASET_ARCHIVE_SHA256 = "c40f74a18d3b61f90feba1e17730e0d38e8b97c05fde7008942e91923d1658fe"

SEED = 42
MAX_TOKENS = 20000
SEQUENCE_LENGTH = 256
EMBEDDING_DIM = 128
RECURRENT_UNITS = 64
DENSE_UNITS = 64
DROPOUT = 0.3  # Simple RNN baseline
LSTM_DROPOUT = 0.4  # Bidirectional LSTM (validation-selected)
SPATIAL_DROPOUT = 0.2
LEARNING_RATE = 0.001
BATCH_SIZE = 128
MAX_EPOCHS = 15
THRESHOLD = 0.5
# Heuristic only (labelled as such in the UI): warn when confidence is below this.
LOW_CONFIDENCE_WARNING = 0.65
LABEL_NAMES = {0: "Negative", 1: "Positive"}
MODEL_FILES = {"simple_rnn": "simple_rnn.keras", "lstm": "lstm.keras"}
MODEL_LABELS = {"simple_rnn": "Simple RNN", "lstm": "Bidirectional LSTM"}

MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
DATASET_DIR = ROOT / "dataset"
