# Dummy vocab for demo (replace with real later)

def load_vocab():
    vocab = {
        0: "<start>",
        1: "a",
        2: "dog",
        3: "on",
        4: "grass",
        5: "<end>"
    }
    return vocab

def decode_caption(indices, vocab):
    words = []
    for idx in indices:
        word = vocab.get(idx, "")
        if word == "<end>":
            break
        words.append(word)
    return " ".join(words)