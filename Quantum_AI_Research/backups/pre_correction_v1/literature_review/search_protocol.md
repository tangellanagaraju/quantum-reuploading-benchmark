# Literature Review Search Protocol

**Researcher:** Tangella Nagaraju  
**Research Title:** Noise-Aware Adaptive Data Re-Uploading in Hybrid Quantum-Classical Neural Networks: A Resource-Constrained Benchmarking Study  
**Date of Execution:** November 2026  
**Scope:** 2017–2026 (Foundational papers to latest state-of-the-art)  
**Total Verified Papers Curated:** 45  

---

## 1. Information Sources & Databases Queried
Searches were conducted across the following primary academic databases and repositories:
- **arXiv** (`quant-ph`, `cs.LG`, `stat.ML`)
- **Nature Publishing Group** (*Nature*, *Nature Communications*, *Nature Physics*, *Nature Computational Science*, *npj Quantum Information*)
- **American Physical Society (APS)** (*Physical Review X*, *PRX Quantum*, *Physical Review Letters*, *Physical Review A*)
- **Quantum Science and Technology** (IOP Publishing)
- **Quantum** (Verein zur Förderung des Open Access Publizierens in den Quantenwissenschaften)
- **IEEE Xplore Digital Library** (*IEEE Transactions on Quantum Engineering*, *IEEE TCAD*, *HPCA*)
- **ACM Digital Library** (*ACM Transactions on Quantum Computing*)
- **Springer Nature** (*Quantum Machine Intelligence*)
- **CrossRef & OpenAlex** (Metadata and DOI verification)

---

## 2. Search Strategy & Query Strings
Keyword search combinations were organized into four conceptual axes:

### Axis 1: Quantum Data Encoding & Re-Uploading
- `"data re-uploading" AND "quantum classifier"`
- `"quantum data encoding" AND ("angle encoding" OR "universal approximation")`
- `"quantum Fourier series" AND "expressive power" AND "data re-uploading"`

### Axis 2: Quantum Architecture Search & Variable Circuits
- `"quantum architecture search" OR "QAS" AND "noise"`
- `"variable structure" AND "variational quantum algorithms"`
- `"differentiable quantum architecture search" OR "quantum circuit search"`
- `"layerwise learning" AND "quantum neural networks"`

### Axis 3: NISQ Noise, Trainability & Barren Plateaus
- `"noise-induced barren plateaus" OR "NIBP" AND "circuit depth"`
- `"NISQ noise" AND "quantum machine learning" AND "trainability"`
- `"depolarizing noise" AND "variational quantum circuits"`
- `"gradient variance" AND "barren plateaus"`

### Axis 4: Hybrid Quantum-Classical & Disciplined Benchmarking
- `"hybrid quantum-classical neural networks" AND "PyTorch"`
- `"benchmarking quantum machine learning" AND "classical baselines"`
- `"resource-constrained" AND "quantum computing"`

---

## 3. Inclusion Criteria (IC)
To ensure publication-grade scientific validity, papers were included only if they satisfied all of the following:
1. **IC1 (Relevance):** Focuses on quantum machine learning, variational quantum circuits, data re-uploading, quantum noise, circuit expressibility, or architecture adaptation.
2. **IC2 (Authenticity):** Possesses an active, resolvable Digital Object Identifier (DOI) or permanent arXiv identifier verified via CrossRef / OpenAlex.
3. **IC3 (Rigorous Evaluation):** Contains either analytical proofs, numerical simulations with documented software tools, or physical quantum hardware execution.
4. **IC4 (Peer Review / High-Impact Preprints):** Published in recognized peer-reviewed journals/conferences or established preprints by reputable research labs (Google Quantum AI, IBM Quantum, Xanadu, MIT, Harvard, Los Alamos).
5. **IC5 (Reproducibility):** Details circuit architectures, gate counts, qubit counts, and optimization methods.

---

## 4. Exclusion Criteria (EC)
Papers were excluded if they met any of the following:
1. **EC1 (No Persistent Identifier):** Blog posts, unverified slide decks, white papers without DOI or arXiv identifier.
2. **EC2 (Irrelevant Focus):** Pure quantum hardware fabrication, unrelated quantum cryptography (QKD), or quantum key distribution without machine learning components.
3. **EC3 (Speculative Advantage):** Claims of "quantum supremacy" or "exponential advantage" on classical tabular datasets without parameter-matched classical baselines or statistical validation.
4. **EC4 (Duplicate Records):** Preprints superseded by peer-reviewed journal versions (the journal version is retained with updated DOI).

---

## 5. Synthesis & Screening Summary
- Total candidate records scanned: 142
- Duplicates removed: 38
- Records screened by abstract & methodology: 104
- Full-text assessed against IC/EC: 62
- Final curated dataset of verified papers: **45 papers** (detailed in `literature_matrix.csv` and `references.bib`).
- Closest competing papers selected for novelty matrix: **10 papers** (detailed in `novelty_comparison.csv`).

---

## 6. Research Gaps Identified
From this systematic review, four major unresolved research gaps were identified (documented in `research_gaps.md`):
1. **Gap 1:** Existing data re-uploading models (e.g., Pérez-Salinas 2020) employ fixed, static depth chosen heuristics without noise awareness, causing severe performance collapse on noisy hardware.
2. **Gap 2:** Quantum Architecture Search methods (e.g., QuantumNAS, Du 2022) are computationally heavy, requiring supernets or thousands of evolutionary circuit evaluations.
3. **Gap 3:** Noise studies (e.g., Wang 2021) identify Noise-Induced Barren Plateaus asymptotically, but lack an online, instance-specific calibration probe to dynamically adjust depth.
4. **Gap 4:** Literature frequently lacks disciplined benchmarking against parameter-matched classical baselines (as critiqued by Bowles 2024).
