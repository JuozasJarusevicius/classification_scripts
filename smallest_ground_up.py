import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from collections import Counter
import re
import string
from tqdm import tqdm

# --------------------
# Preprocessing utils
# --------------------

def tokenize(text):
    # Simple whitespace + punctuation splitter, lowercase
    text = text.lower()
    tokens = re.findall(r'\b\w+\b', text)
    return tokens

def build_vocab(texts, min_freq=2):
    counter = Counter()
    for t in texts:
        counter.update(tokenize(t))
    # Words that appear at least min_freq times
    vocab = {w for w, c in counter.items() if c >= min_freq}
    # Add special tokens
    word2idx = {'<pad>':0, '<unk>':1}
    for w in sorted(vocab):
        word2idx[w] = len(word2idx)
    return word2idx

def build_char_vocab(texts):
    chars = set()
    for t in texts:
        for ch in t:
            chars.add(ch)
    char2idx = {'<pad>':0}
    for ch in sorted(chars):
        char2idx[ch] = len(char2idx)
    return char2idx

def encode_word(word, char2idx, max_char_len):
    chars = list(word)
    chars = chars[:max_char_len]
    idxs = [char2idx.get(c, 0) for c in chars]
    # pad chars
    while len(idxs) < max_char_len:
        idxs.append(0)
    return idxs

def encode_text(text, word2idx, char2idx, max_words, max_chars):
    tokens = tokenize(text)[:max_words]
    word_ids = []
    char_ids = []
    for w in tokens:
        word_ids.append(word2idx.get(w, word2idx['<unk>']))
        char_ids.append(encode_word(w, char2idx, max_chars))
    # pad words
    while len(word_ids) < max_words:
        word_ids.append(word2idx['<pad>'])
        char_ids.append([0]*max_chars)
    return word_ids, char_ids

# --------------------
# Dataset
# --------------------

class TextDataset(Dataset):
    def __init__(self, texts, labels, word2idx, char2idx, max_words=50, max_chars=10):
        self.texts = texts
        self.labels = labels
        self.word2idx = word2idx
        self.char2idx = char2idx
        self.max_words = max_words
        self.max_chars = max_chars

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        wids, cids = encode_text(self.texts[idx], self.word2idx, self.char2idx,
                                 self.max_words, self.max_chars)
        return {
            'word_ids': torch.tensor(wids, dtype=torch.long),
            'char_ids': torch.tensor(cids, dtype=torch.long),
            'label': torch.tensor(self.labels[idx], dtype=torch.long)
        }

# --------------------
# Model (from previous)
# --------------------

class CharAttention(nn.Module):
    def __init__(self, char_vocab_size, char_embed_dim=30, char_hidden_dim=50):
        super().__init__()
        self.char_emb = nn.Embedding(char_vocab_size, char_embed_dim, padding_idx=0)
        self.char_lstm = nn.LSTM(char_embed_dim, char_hidden_dim, batch_first=True, bidirectional=True)
        self.char_attn = nn.Linear(char_hidden_dim * 2, 1)

    def forward(self, x):
        batch_size, max_words, max_chars = x.size()
        x = x.view(batch_size * max_words, max_chars)
        emb = self.char_emb(x)
        outputs, _ = self.char_lstm(emb)
        attn_weights = F.softmax(self.char_attn(outputs).squeeze(-1), dim=1)
        attended = torch.sum(outputs * attn_weights.unsqueeze(-1), dim=1)
        attended = attended.view(batch_size, max_words, -1)
        return attended

class WordAttention(nn.Module):
    def __init__(self, input_dim, hidden_dim=100):
        super().__init__()
        self.linear = nn.Linear(input_dim, hidden_dim)
        self.attn = nn.Linear(hidden_dim, 1)

    def forward(self, x, mask=None):
        h = torch.tanh(self.linear(x))
        scores = self.attn(h).squeeze(-1)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        attn_weights = F.softmax(scores, dim=1)
        attended = torch.sum(x * attn_weights.unsqueeze(-1), dim=1)
        return attended, attn_weights

class CharWordAttentionClassifier(nn.Module):
    def __init__(self, vocab_size, char_vocab_size, word_embed_dim=100, char_embed_dim=30,
                 char_hidden_dim=50, hidden_dim=128, n_classes=2, padding_idx=0):
        super().__init__()
        self.word_emb = nn.Embedding(vocab_size, word_embed_dim, padding_idx=padding_idx)
        self.char_attn = CharAttention(char_vocab_size, char_embed_dim, char_hidden_dim)
        combined_dim = word_embed_dim + char_hidden_dim * 2
        self.word_attn = WordAttention(combined_dim, hidden_dim)
        self.classifier = nn.Sequential(
            nn.Linear(combined_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_classes)
        )

    def forward(self, word_ids, char_ids, mask=None):
        word_emb = self.word_emb(word_ids)
        char_emb = self.char_attn(char_ids)
        combined = torch.cat([word_emb, char_emb], dim=-1)
        attended, attn_weights = self.word_attn(combined, mask=mask)
        logits = self.classifier(attended)
        return logits, attn_weights

# --------------------
# Training
# --------------------

def train_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss, total_correct, total = 0, 0, 0
    for batch in tqdm(dataloader, desc="Training"):
        word_ids = batch['word_ids'].to(device)
        char_ids = batch['char_ids'].to(device)
        labels = batch['label'].to(device)
        mask = (word_ids != 0).long()

        optimizer.zero_grad()
        logits, _ = model(word_ids, char_ids, mask)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=1)
        total_correct += (preds == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, total_correct / total

def eval_epoch(model, dataloader, criterion, device):
    model.eval()
    total_loss, total_correct, total = 0, 0, 0
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            word_ids = batch['word_ids'].to(device)
            char_ids = batch['char_ids'].to(device)
            labels = batch['label'].to(device)
            mask = (word_ids != 0).long()

            logits, _ = model(word_ids, char_ids, mask)
            loss = criterion(logits, labels)

            total_loss += loss.item() * labels.size(0)
            preds = logits.argmax(dim=1)
            total_correct += (preds == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, total_correct / total

# --------------------
# Example usage
# --------------------

if __name__ == '__main__':
    import pandas as pd
    from sklearn.model_selection import train_test_split

    # Load your CSV with pandas: must have columns "text" and "label"
    df = pd.read_csv(r'C:\Users\jaruj\Desktop\bumblebee\training14\base_data\data14_fixed.csv')  # replace with your file path
    texts = df['text'].tolist()
    labels = df['label'].tolist()

    # Build vocabularies
    word2idx = build_vocab(texts, min_freq=2)
    char2idx = build_char_vocab(texts)

    # Dataset params
    max_words = 500
    max_chars = 10

    # Split dataset
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels, test_size=0.2, random_state=42)

    train_ds = TextDataset(train_texts, train_labels, word2idx, char2idx, max_words, max_chars)
    val_ds = TextDataset(val_texts, val_labels, word2idx, char2idx, max_words, max_chars)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32)

    # Model & training setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = CharWordAttentionClassifier(
        vocab_size=len(word2idx),
        char_vocab_size=len(char2idx),
        word_embed_dim=100,
        char_embed_dim=30,
        char_hidden_dim=50,
        hidden_dim=128,
        n_classes=2,
        padding_idx=word2idx['<pad>']
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    epochs = 1
    for epoch in range(epochs):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = eval_epoch(model, val_loader, criterion, device)
        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
        
    torch.save(model, 'full_model.pth')
    print("Full model saved to full_model.pth")
