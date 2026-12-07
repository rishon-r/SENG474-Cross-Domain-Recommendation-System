# Contribution Log

Maintained by the project lead (Soorya Vasudevan). Updated at each milestone; compiled into the Milestone 6 report.

## Milestone 1: Proposal (Sep 24, 2026)
| Member | Contributions |
|---|---|
| Rishon Rajesh | Problem definition (formal notation, mappings, scoring); GitHub repository setup |
| Sahil Sanghvi | Abstract; running example |
| Sam Sanjay Satish | Motivation and motivating example; team justification and author list |
| Soorya Vasudevan (lead) | Introduction and literature grounding (EMCDR, PTUPCDR, MacCDR, CATN); original-work appendix; coordination, final review and submission |

## Milestone 2: Background & Related Work (Oct 7, 2026)
| Member | Contributions |
|---|---|
| Soorya Vasudevan (lead) | Abstract, introduction, two-level hierarchy and taxonomy figure, positioning; review of all sections against the manual; coordination and final assembly |
| Rishon Rajesh | History; Prior Work (shared, personalised and cluster-based mapping, Sections 3.1–3.3) |
| Sahil Sanghvi | Comparative analysis (Section 4) and comparison table (Table 1) |
| Sam Sanjay Satish | Figures 1–2 (hierarchy figure and Venn diagram), references and formatting |

## Milestone 3: Proposed Solution (Nov 4, 2026)
| Member | Contributions |
|---|---|
| Soorya Vasudevan (lead) | Task split and coordination; review of report against the manual's marking scheme; verified code matches the report (mapping models, training loss, NDCG); review of README against the recommended structure; final checklist and submission |
| Rishon Rajesh | Formal definition math and pseudo-code; initial README and requirements |
| Sam Sanjay Satish | Pipeline implementation (`src/`), quickstart, tests, configs incl. debug run, README updates |
| Sahil Sanghvi | Abstract and introduction; illustrative pipeline figure (Figure 1); Implementation section and AI-use citation; references and LaTeX formatting of the report |
## Milestone 4: Evaluation (Nov 18, 2026)
| Member | Contributions |
|---|---|
| Soorya Vasudevan (lead) | Reviewed the method and results against the code; Research questions; investigated why the mappings scored below random; consolidated overlapping evaluation text; review against the marking scheme; coordination |
| Rishon Rajesh | Evaluation strategy and hyperparameter grid; Dataset section and statistics, experiment design; preprocessing |
| Sam Sanjay Satish | Cross-validation and final test runs on full data; mapping diagnostic; results files and charts in the repo; report assembly |
| Sahil Sanghvi | Code and cross-validation experiments; baselines |
## Milestone 5: 3MT Talk (Dec 1–2, 2026)
| Member | Contributions |
|---|---|
| All members | Slide deck and talk script prepared together; condensed the deck into the single required slide |
| Soorya Vasudevan (lead) | Opened the talk: introduced the team and the cold-start problem (a new user on a book site with no history), explained transferring movie taste to books through a learned mapping, presented the dataset (297,529 movie users, 1.86M book users, 116,356 overlap users, 5.7%) and posed the research question of which mapping works best as overlap shrinks |
| Rishon Rajesh | Presented the research gap (prior work judged by rating prediction rather than ranking for new users; little study of how the best mapping changes with overlap; strategies compared under different setups) and our approach (one pipeline changing only the mapping; 20% of overlap users held out as new users with book ratings hidden; three mappings compared against random and popularity on the top 10) |
| Sahil Sanghvi | Presented why the problem matters (overlap is scarce on real platforms; failures of standard methods need explaining) and prior work (embed-then-map: EMCDR's single shared mapping, PTUPCDR's per-user mapping, cluster-based mapping per group) |
| Sam Sanjay Satish | Presented the results (no mapping beat popularity; all scored below random; overlap and settings made no difference) and the explanation (rating-trained profiles made every user look like an "average reader", so 2,000 test users received about 25 distinct, mostly obscure books), plus the next step of training profiles on what people read |
