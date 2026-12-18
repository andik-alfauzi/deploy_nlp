import streamlit as st
import torch
import torch.nn as nn
import math
import json

# 1. Konfigurasi Halaman Streamlit
st.set_page_config(
    page_title="Sistem QA UAV Geospasial",
    page_icon="🚁",
    layout="centered"
)

# 2. Definisi Arsitektur Model
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

class BaselineTransformerModel(nn.Module):
    def __init__(self, vocab_size, d_model=256, nhead=8, num_encoder_layers=3, num_decoder_layers=3, dim_feedforward=512, dropout=0.1):
        super(BaselineTransformerModel, self).__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model)

        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.out = nn.Linear(d_model, vocab_size)

    def forward(self, src, tgt, src_key_padding_mask=None, tgt_key_padding_mask=None, memory_key_padding_mask=None):
        src_emb = self.pos_encoder(self.embedding(src) * math.sqrt(self.d_model))
        tgt_emb = self.pos_encoder(self.embedding(tgt) * math.sqrt(self.d_model))

        tgt_seq_len = tgt.size(1)
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt_seq_len).to(src.device)

        output = self.transformer(
            src_emb, tgt_emb,
            tgt_mask=tgt_mask,
            src_key_padding_mask=src_key_padding_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask
        )
        return self.out(output)

# 3. Load Vocabulary & Model dengan Caching
@st.cache_resource
def load_assets():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load vocab.json
    with open('vocab.json', 'r', encoding='utf-8') as f:
        vocab_data = json.load(f)
    
    word2index = vocab_data["word2index"]
    index2word = {int(k): v for k, v in vocab_data["index2word"].items()}
    vocab_size = len(word2index)
    
    # Inisialisasi model
    model = BaselineTransformerModel(vocab_size=vocab_size).to(device)
    model.load_state_dict(torch.load('best_transformer_model.pth', map_location=device))
    model.eval()
    
    return model, word2index, index2word, device

try:
    model, word2index, index2word, device = load_assets()
    model_loaded = True
except Exception as e:
    model_loaded = False
    st.error(f"Gagal memuat model atau vocabulary. Pastikan `best_transformer_model.pth` dan `vocab.json` ada di direktori yang sama dengan `app.py`. Error: {e}")

# 4. Fungsi Preprocessing & Inference (Greedy Decoding)
def tokenize_and_pad(text, word2index, max_len=50):
    tokens = [word2index.get(w, word2index.get("<UNK>", 3)) for w in text.strip().split()]
    tokens = [word2index.get("<SOS>", 1)] + tokens + [word2index.get("<EOS>", 2)]
    if len(tokens) < max_len:
        tokens += [word2index.get("<PAD>", 0)] * (max_len - len(tokens))
    else:
        tokens = tokens[:max_len]
    return torch.tensor(tokens).unsqueeze(0)  # Tambah dimensi batch

def decode_sequence(indices, index2word):
    words = []
    for idx in indices:
        word = index2word.get(idx, "<UNK>")
        if word == "<EOS>":
            break
        if word not in ["<PAD>", "<SOS>", "<UNK>"]:
            words.append(word)
    return " ".join(words)

def generate_answer(question, model, word2index, index2word, device, max_len=50):
    src = tokenize_and_pad(question, word2index, max_len=max_len).to(device)
    sos_idx = word2index.get("<SOS>", 1)
    eos_idx = word2index.get("<EOS>", 2)
    
    ys = torch.tensor([[sos_idx]]).to(device)
    pred_indices = []
    
    with torch.no_grad():
        for _ in range(max_len):
            out = model(src, ys)
            next_word = out[:, -1].argmax(dim=-1).item()
            ys = torch.cat([ys, torch.tensor([[next_word]]).to(device)], dim=1)
            pred_indices.append(next_word)
            if next_word == eos_idx:
                break
                
    return decode_sequence(pred_indices, index2word)

# ---------------------------------------------------------
# 5. Antarmuka Pengguna (UI)
# ---------------------------------------------------------
st.title("🚁 Sistem QA UAV Geospasial")
st.markdown("""
Aplikasi *Question Answering* (QA) otomatis berbasis **Baseline Transformer** untuk domain **UAV Geospasial** 
(Perencanaan Misi UAV, Produk Fotogrametri, GIS/nDSM, dan Segmentasi Citra).
""")

with st.expander("ℹ️ Informasi Model & Proyek"):
    st.write("**Nama:** Andik Al Fauzi | **NIM:** 251012000100")
    st.write("**Arsitektur:** Transformer Encoder-Decoder (3 Encoder, 3 Decoder, d_model=256, nhead=8)")
    st.write("**Metrik Evaluasi (Test Set):** Rouge-L: `0.3793` | BERTScore F1: `0.7720`")

st.divider()

# Input contoh pertanyaan untuk memudahkan pengujian
contoh_pertanyaan = [
    "Pilih contoh pertanyaan...",
    "Apa fungsi pengaturan front overlap 70% dan sidelap 60% dalam misi UAV?",
    "Apa yang dimaksud dengan rasio basis-terhadap-tinggi (B/H ratio) dalam perencanaan survei fotogrametri UAV?",
    "Apa perbedaan mendasar antara citra perspektif mentah hasil UAV dan true orthophoto?",
    "Mengapa sistem koordinat terproyeksi seperti UTM lebih disarankan daripada WGS84 berbasis derajat?"
]

pilihan = st.selectbox("Contoh Pertanyaan:", contoh_pertanyaan)
default_text = "" if pilihan == "Pilih contoh pertanyaan..." else pilihan

user_question = st.text_area(
    "Masukkan pertanyaan seputar UAV Geospasial:",
    value=default_text,
    height=100,
    placeholder="Ketik pertanyaan Anda di sini..."
)

max_len_slider = st.slider("Panjang maksimal jawaban (token):", min_value=20, max_value=100, value=50)

if st.button("Jawab Pertanyaan", type="primary", use_container_width=True):
    if not model_loaded:
        st.warning("Model belum siap digunakan.")
    elif not user_question.strip():
        st.warning("Silakan masukkan pertanyaan terlebih dahulu.")
    else:
        with st.spinner("Sedang memproses jawaban..."):
            answer = generate_answer(
                user_question, model, word2index, index2word, device, max_len=max_len_slider
            )
            st.subheader("Jawaban:")
            if answer.strip():
                st.success(answer)
            else:
                st.info("Model tidak dapat menghasilkan jawaban untuk pertanyaan tersebut.")