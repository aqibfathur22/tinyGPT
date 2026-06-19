import sentencepiece as spm
import torch
import os
from tinygpt import TinyGPT

sp = spm.SentencePieceProcessor()
sp.load("tokenizer.model")

model = TinyGPT()

save_model = "model_char_1.5031.pth"

if os.path.exists(save_model):
    model.load_state_dict(torch.load(save_model))
    print("Berhasil memuat " + save_model)
else:
    print("Peringatan: model_weights.pth tidak ditemukan. Pastikan sudah menjalankan tinygpt.py untuk training.")

context = torch.tensor([sp.encode("ikan merupakan")], dtype=torch.long)

out = model.generate(context, max_new_tokens=100)

print("\nGenerated text:\n")

generated_ids = out[0].tolist()
print(sp.decode(generated_ids))