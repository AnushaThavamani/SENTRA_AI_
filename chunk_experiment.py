from __future__ import annotations
import csv, os
from pathlib import Path
import fitz
import numpy as np
import faiss
from app.rag.chunker import PageChunker
from app.rag.embeddings import SentenceTransformerEmbedder
from app.rag.pdf_processor import PDFProcessor

PAPERS = {"transformer":"Attention.pdf","resnet":"ML.pdf","gcn":"semisupervised.pdf"}
CONFIGS = [(500,50),(250,50),(250,100),(800,150),(150,50)]

# keys derived from make_label_sheet CORRECT answers; corrected for text occurrence
KEYS = {
 (1,"transformer",1): ["6"],
 (1,"transformer",2): ["512"],
 (1,"transformer",3): ["8"],
 (1,"transformer",4): ["2048"],
 (1,"transformer",5): ["Adam"],
 (1,"transformer",6): ["4000"],
 (1,"transformer",7): ["scaled","softmax"],
 (1,"resnet",1): ["residual"],
 (1,"resnet",2): ["SGD","256"],
 (1,"resnet",3): ["0.1"],
 (1,"resnet",4): ["0.0001","0.9"],
 (1,"resnet",5): ["dropout"],
 (1,"resnet",6): ["1x1","3x3"],
 (1,"resnet",7): ["3.57"],
 (1,"gcn",1): ["propagation"],
 (1,"gcn",2): ["two"],
 (1,"gcn",3): ["16"],
 (1,"gcn",4): ["0.5","dropout"],
 (1,"gcn",5): ["Adam","0.01"],
 (1,"gcn",6): ["Cora"],
 (1,"gcn",7): ["81.5"],
 (2,"transformer",1): ["6"],
 (2,"transformer",2): ["512"],
 (2,"transformer",3): ["8","64"],
 (2,"transformer",4): ["2048"],
 (2,"transformer",5): ["0.9","0.98"],
 (2,"transformer",6): ["4000"],
 (2,"transformer",7): ["beam","0.6"],
 (2,"resnet",1): ["0.0001","0.9"],
 (2,"resnet",2): ["256","0.1"],
 (2,"resnet",3): ["3.57"],
 (2,"resnet",4): ["3.6"],
 (2,"resnet",5): ["28.54","25.03"],
 (2,"resnet",6): ["6.43","6.61"],
 (2,"resnet",7): ["1x1","3x3"],
 (2,"gcn",1): ["0.5"],
 (2,"gcn",2): ["20"],
 (2,"gcn",3): ["1,000","500"],
 (2,"gcn",4): ["81.5"],
 (2,"gcn",5): ["200"],
 (2,"gcn",6): ["2,708"],
 (2,"gcn",7): ["64"],
}

# gold questions
gold_rows = list(csv.DictReader(open("results/gold_answers.csv", encoding="utf-8")))
gold_q = {}
for r in gold_rows:
    gold_q[(int(r["set"]), r["paper"], r["q_no"])] = r["question"]

def full_text(pdf):
    doc = fitz.open(pdf)
    t = "\n".join(pg.get_text() for pg in doc)
    doc.close()
    return t

# verify keys; build kept list
kept = []  # (set,paper,qno,question,keys)
dropped = []
for (setno,paper,qno), ks in KEYS.items():
    txt = full_text(PAPERS[paper])
    if all(k.lower() in txt.lower() for k in ks):
        kept.append((setno, paper, qno, gold_q[(setno, paper, str(qno))], ks))
    else:
        missing = [k for k in ks if k.lower() not in txt.lower()]
        dropped.append((setno, paper, qno, ks, missing))

# write chunk_keys.csv
with open("results/chunk_keys.csv","w",newline="",encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["set","paper","q_no","question","keys","status","missing_keys"])
    for setno,paper,qno,q,ks in kept:
        w.writerow([setno,paper,qno,q,";".join(ks),"kept",""])
    for setno,paper,qno,ks,missing in dropped:
        q = gold_q.get((setno,paper,str(qno)),"")
        w.writerow([setno,paper,qno,q,";".join(ks),"dropped",(";".join(missing))])
print("kept", len(kept), "dropped", len(dropped))
for d in dropped: print("DROPPED", d)

# embedder
embedder = SentenceTransformerEmbedder()

def chunk_and_index(pdf, size, overlap):
    report = PDFProcessor().extract_files([pdf])
    chunks = PageChunker(size, overlap).chunk_pages(report.pages)
    vecs = np.asarray(embedder.encode([c.text for c in chunks]), dtype=np.float32)
    idx = faiss.IndexFlatL2(vecs.shape[1])
    idx.add(vecs)
    return chunks, idx

def retrieve_topk(chunks, idx, question, k):
    qv = np.asarray(embedder.encode([question]), dtype=np.float32)
    _, ids = idx.search(qv, k)
    out = []
    for i in ids[0]:
        if i >= 0:
            out.append(chunks[i])
    return out

def contains_all(chunk_text, keys):
    low = chunk_text.lower()
    return all(k.lower() in low for k in keys)

# run experiments
recall_rows = []
for (size, overlap) in CONFIGS:
    for paper in ["transformer","resnet","gcn"]:
        pdf = PAPERS[paper]
        chunks, idx = chunk_and_index(pdf, size, overlap)
        qs = [x for x in kept if x[1]==paper]
        # aggregate over sets
        for set_filter in (None, 1, 2):
            qs_f = [x for x in qs if (set_filter is None or x[0]==set_filter)]
            if not qs_f: continue
            r3 = r5 = 0
            for (setno, p, qno, q, ks) in qs_f:
                top3 = retrieve_topk(chunks, idx, q, 3)
                top5 = retrieve_topk(chunks, idx, q, 5)
                if any(contains_all(c.text, ks) for c in top3):
                    r3 += 1
                if any(contains_all(c.text, ks) for c in top5):
                    r5 += 1
            recall_rows.append({
                "chunk_size": size, "overlap": overlap, "paper": paper,
                "set_filter": "all" if set_filter is None else set_filter,
                "n_questions": len(qs_f),
                "recall_at_3": round(r3/len(qs_f),3),
                "recall_at_5": round(r5/len(qs_f),3),
            })

with open("results/chunk_recall.csv","w",newline="",encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(recall_rows[0].keys()))
    w.writeheader(); w.writerows(recall_rows)
print("wrote results/chunk_recall.csv rows=", len(recall_rows))
# print summary
for r in recall_rows:
    if r["set_filter"]=="all":
        print(f"config=({r['chunk_size']},{r['overlap']}) paper={r['paper']} n={r['n_questions']} R@3={r['recall_at_3']} R@5={r['recall_at_5']}")
PY