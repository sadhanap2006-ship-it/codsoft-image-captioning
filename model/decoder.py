import torch
import torch.nn as nn

class Decoder(nn.Module):
    def __init__(self, vocab_size, embed_size=256, hidden_size=512):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(embed_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, features, captions):
        embeddings = self.embed(captions)
        inputs = torch.cat((features.unsqueeze(1), embeddings), dim=1)
        outputs, _ = self.lstm(inputs)
        return self.fc(outputs)

    def generate(self, features, max_len=20):
        result = []
        inputs = features.unsqueeze(1)

        states = None

        for _ in range(max_len):
            outputs, states = self.lstm(inputs, states)
            outputs = self.fc(outputs.squeeze(1))
            predicted = outputs.argmax(1)

            result.append(predicted.item())
            inputs = self.embed(predicted).unsqueeze(1)

        return result