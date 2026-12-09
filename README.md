# Tech Stack Recommender — DecodeLabs AI Project 3

**AI Recommendation Logic** · Batch 2026 · Malik Abdul Rehman Nasir

A content-based recommendation engine that maps a user's skills and interests to the job roles (the "items") in `raw_skills.csv`, and returns the **Top 3** career paths with a match percentage, the skills to learn next, and a suggested tech stack.

## How it works (Input → Process → Output)

| Step | What the code does |
|---|---|
| 1. Ingestion | Asks for **at least 3** skills, each optionally rated 1–5 (e.g. `Python:5`). |
| 2. Scoring | Maps every term onto one shared vocabulary (synonyms such as `k8s → kubernetes`, small typo fixes), builds **TF-IDF** vectors, and calculates **cosine similarity** between the user and every role. |
| 3. Sorting | Ranks roles by score, highest first. |
| 4. Filtering | Keeps only the Top-N (3) so the user isn't overloaded with choices. |

**Formulas (implemented by hand, no ML libraries):**

- TF = weight of term in document ÷ total weight in document
- IDF = log(total documents ÷ documents containing the term). Common skills such as Git or Python count for less, and specific ones such as Terraform count for more.
- cos(θ) = (A · B) ÷ (‖A‖ ‖B‖), a score from 0 to 1 shown as a % match

**Cold start:** if none of the skills are in the dataset, the engine falls back to the most in-demand roles (the `demand_score` column) instead of returning nothing.

## Run it

Needs Python 3.8+ only, with no installs. Open the folder in PyCharm and run `main.py`, or:

```bash
python main.py
```

## Example

```
Your skills > Python, Cloud Computing, Automation

Top 3 career paths for you:

  1. DevOps Engineer                   47.0% match  [#########-----------]
     You have : Automation, Cloud Computing, Python
     Learn next: Docker, CI/CD, Kubernetes, Linux
     Tech stack: Docker + Kubernetes + Jenkins + Terraform + AWS

  2. Site Reliability Engineer         44.6% match
  3. Cloud Engineer                    38.0% match
```

## Files

- `main.py`: the engine and command-line interface
- `raw_skills.csv`: 24 job roles × 77 unique skills, with tech stack and demand score
