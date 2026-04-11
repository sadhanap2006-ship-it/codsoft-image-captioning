# Optional combined model (not required for basic version)

from model.encoder import Encoder
from model.decoder import Decoder

class CaptionModel:
    def __init__(self, vocab_size):
        self.encoder = Encoder()
        self.decoder = Decoder(vocab_size)