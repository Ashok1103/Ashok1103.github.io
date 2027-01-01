---
title: "Evaluating a RAG pipeline I built over my own research"
date: 2026-12-21 04:00:00 -0500
categories: [Machine Learning, RAG]
tags: [rag, llm, retrieval, anthropic, evaluation]
math: true
---

I built a small RAG app a while back that answers questions about my weak gravitational lensing forward model paper. Chunking, embeddings, cosine similarity search, Claude for generation, all written from scratch with no LangChain or LlamaIndex. It worked. You could ask it "what is the $S_8$ tension" and get a correct answer pulled from the right part of the paper.

But "it worked" isn't a number. I had no idea how often retrieval actually found the right chunk, whether hybrid retrieval was pulling its weight over plain cosine similarity, or whether the answers were actually grounded in what got retrieved versus the model quietly filling in gaps with outside knowledge. So I built an evaluation harness to find out, and the results were more interesting than I expected.

## The setup

The corpus is my own paper: a from-scratch weak lensing forward model reproducing the $S_8$ tension between Planck and KiDS-1000. After stripping LaTeX markup and chunking into overlapping 90-word windows, I ended up with 27 chunks. Small, but dense. Every sentence in a physics paper carries information, so even a 27-chunk corpus is a real test of whether retrieval can tell "the right chunk" from "a chunk about the same general topic."

I wrote 35 question-answer pairs by hand, each labeled with the exact chunk index (or indices) that answers it, split into three difficulty tiers:

- **Easy** (12): a fact stated directly in one chunk, like "what transfer function does the paper use?"
- **Medium** (13): the same kind of fact, but phrased differently than the paper's own wording
- **Hard** (10): requires combining two separately-stated facts into one answer, like connecting the growth factor definition to the power spectrum normalization to explain how P(k,z) is derived

Five of the hard questions are flagged as genuine two-chunk questions, where I track not just "did retrieval find either chunk" but "did it find both."

## Retrieval: cosine vs BM25 vs hybrid

I compared three retrieval methods: cosine similarity over sentence-transformer embeddings (`all-MiniLM-L6-v2`), BM25 keyword search, and a hybrid combining both (cosine weighted 0.7, BM25 weighted 0.3, after min-max normalizing BM25 scores onto the same [0, 1] scale as cosine).

| Method | Recall@1 | Recall@3 |
|---|---|---|
| Cosine only | 0.543 | 0.686 |
| BM25 only | 0.486 | 0.714 |
| **Hybrid** | **0.571** | **0.800** |

Hybrid scored highest on every metric, though its recall@1 lead over cosine is a single question out of 35. The clearer gain is at recall@3 and on the hardest test: of the five questions that genuinely need two different chunks, hybrid found both chunks in the top 3 for 60% of them, same as cosine alone, while BM25 alone only managed 40%.

The result I didn't expect: on the medium-difficulty questions, the ones deliberately phrased differently from the paper's own wording, BM25 beat cosine (0.769 vs 0.538 recall@3). My intuition going in was that semantic embeddings should have the edge exactly when a question is paraphrased, since that's the whole pitch of embedding-based search over keyword matching. But the paper is short and jargon-dense. Even a "paraphrased" question about the $S_8$ tension still contains the literal string "$S_8$," "$\Omega_m$," or "$\sigma_8$," and those are distinctive enough that keyword matching does fine. With only 27 chunks, there isn't much room for the embedding model to show its advantage over the terms themselves doing the work. Hybrid still came out ahead overall by combining both signals, but it's a good reminder that embeddings aren't automatically better just because they're the more sophisticated tool.

## Faithfulness: is the answer actually grounded?

Recall tells you whether the right chunk made it into the context window. It says nothing about whether the generated answer actually stuck to that context once it got there. So I added a second Claude call that judges each answer purely for groundedness, not quality, not helpfulness, just whether every claim in the answer traces back to the retrieved chunks.

Running this against the hybrid pipeline (the one I actually ship) across all 35 questions:

- **Fully grounded**: 24 (68.6%)
- **Partially grounded**: 11 (31.4%)
- **Ungrounded**: 0 (0%)

Zero outright hallucination is the headline most people would stop at. But a third of the answers added something the retrieved chunks didn't actually say, and that number is worth more than the zero.

I spot-checked the judge's reasoning on several of the partially-grounded cases to make sure it wasn't being overly strict about harmless paraphrasing. It wasn't. The two clearest examples both followed the same pattern: the retrieved chunks state two facts separately but never state their combination, and the model bridges that gap itself. One question asked how the growth factor and the power spectrum normalization combine to give $P(k,z)$. The retrieved chunks give the $z=0$ normalization formula and the growth factor definition as two separate statements. The model's answer correctly combined them into

$$P(k,z) = D^2(z)\, P(k,0)$$

the standard relation in cosmology, but that exact combination never appears in the retrieved text. The judge flagged it, correctly, because the model used outside knowledge to make the connection rather than quoting a connection that was actually there.

That's a meaningfully different failure mode than hallucination. The model isn't inventing facts, it's doing legitimate physics synthesis that happens to not be traceable to the specific sentences it was given. For a tool meant to let you interrogate your own paper, that distinction matters: a user skimming the answer might assume every sentence is a direct quote when some of it is the model correctly reasoning past what's on the page.

## What I took away from this

The hybrid retrieval design wasn't a coin flip that happened to land well, it scored highest on every metric I measured, with the biggest gap at recall@3. That's a cleaner result than I expected from what started as a from-scratch side project.

The more useful finding was the faithfulness breakdown. Zero hallucination sounds like a clean bill of health, but the real story is that even a working RAG pipeline with solid retrieval will sometimes let the generator connect dots that the retrieved context didn't connect for it. Measuring that required building a second evaluation layer on top of retrieval accuracy, not just trusting that "found the right chunk" means "gave the right answer for the right reason."

Code, the full QA dataset, and the raw per-question eval output are on GitHub: [LLM RAG Lensing Research](https://github.com/Ashok1103/LLM-RAG-Lensing-Research).
