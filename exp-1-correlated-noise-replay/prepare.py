import torch, pyarrow.parquet as pq
from transformers import BertTokenizer, BertForSequenceClassification

p = "../../models/bert-tiny"
t = BertTokenizer.from_pretrained(p)
print(t.vocab_size, t("hello world"))
m = BertForSequenceClassification.from_pretrained(p, num_labels=4)
for s in ["test", "train"]:
    f = "../../data/ag_news/" + s
    a = pq.read_table(f + ".parquet")
    print(a.schema, len(a))
    x = t(
        a["text"].to_pylist(),
        padding="max_length",
        max_length=128,
        truncation=True,
        return_tensors="pt",
    )
    torch.save(
        (x.input_ids, x.attention_mask, torch.tensor(a["label"].to_pylist())), f + ".pt"
    )
