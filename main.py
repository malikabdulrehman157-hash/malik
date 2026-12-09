"""
DecodeLabs - Artificial Intelligence | Project 3: AI Recommendation Logic
Tech Stack Recommender (Content-Based Filtering)

Author: Malik Abdul Rehman Nasir

How it works (Input -> Process -> Output):
  1. Ingestion : the user enters at least 3 skills / interests (optionally rated 1-5).
  2. Scoring   : skills are mapped into a shared vocabulary, turned into TF-IDF
                 vectors, and compared with every job role using cosine similarity.
  3. Sorting   : roles are ranked by score, highest first.
  4. Filtering : only the Top-N (default 3) roles are shown, with the matched skills,
                 the skills still to learn, and the suggested tech stack.

Cold start: if none of the user's skills are recognised, the engine falls back to
the most in-demand roles ("trending fallback") instead of returning nothing.

Uses only the Python standard library - no installs needed.
"""

import csv
import io
import math
import os
from difflib import get_close_matches

DATASET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw_skills.csv")
MIN_INPUTS = 3

# Built-in copy of the dataset. If raw_skills.csv is missing, the script
# recreates it from this text, so the program always runs.
DEFAULT_DATA = """role,skills,tech_stack,demand_score
Data Scientist,Python;SQL;Machine Learning;Statistics;Data Analysis;Pandas;Data Visualization,Python + Jupyter + Pandas + scikit-learn + Tableau,92
Machine Learning Engineer,Python;Machine Learning;Deep Learning;TensorFlow;PyTorch;Docker;MLOps,Python + PyTorch + TensorFlow + MLflow + Docker,95
AI Research Scientist,Python;Deep Learning;PyTorch;Mathematics;Statistics;NLP;Computer Vision,Python + PyTorch + Hugging Face + CUDA,70
Data Analyst,SQL;Excel;Data Analysis;Data Visualization;Statistics;Tableau;Power BI,SQL + Excel + Tableau + Power BI,88
Data Engineer,Python;SQL;Spark;ETL;Cloud Computing;Airflow;Data Warehousing,Python + Apache Spark + Airflow + Snowflake + AWS,90
DevOps Engineer,Linux;Docker;Kubernetes;CI/CD;Automation;Cloud Computing;Python;Git,Docker + Kubernetes + Jenkins + Terraform + AWS,93
Cloud Engineer,Cloud Computing;AWS;Azure;Networking;Linux;Terraform;Automation,AWS + Azure + Terraform + CloudFormation,91
Cloud Architect,Cloud Computing;AWS;Azure;System Design;Security;Networking;Kubernetes,AWS + Azure + Kubernetes + Terraform,85
Site Reliability Engineer,Linux;Kubernetes;Monitoring;Automation;Python;Cloud Computing;Incident Response,Kubernetes + Prometheus + Grafana + Python + GCP,84
System Administrator,Linux;Windows Server;Networking;Bash;Automation;Security;Troubleshooting,Linux + Windows Server + Bash + PowerShell + Ansible,72
Backend Developer,Java;Python;SQL;APIs;Git;Data Structures;System Design,Java + Spring Boot + Python + PostgreSQL + REST APIs,94
Frontend Developer,JavaScript;HTML;CSS;React;TypeScript;UI Design;Git,JavaScript + TypeScript + React + Tailwind CSS,89
Full Stack Developer,JavaScript;React;Node.js;SQL;APIs;Git;HTML;CSS,React + Node.js + Express + PostgreSQL + Docker,93
Mobile App Developer,Kotlin;Swift;Flutter;APIs;UI Design;Git;Firebase,Kotlin + Swift + Flutter + Firebase,82
Cybersecurity Analyst,Security;Networking;Linux;Incident Response;SIEM;Python;Threat Analysis,Splunk + Wireshark + Kali Linux + Python,90
Penetration Tester,Security;Networking;Linux;Python;Bash;Ethical Hacking;Threat Analysis,Kali Linux + Burp Suite + Metasploit + Nmap,78
Database Administrator,SQL;Database Management;PostgreSQL;Backup and Recovery;Performance Tuning;Security;Linux,PostgreSQL + MySQL + Oracle + SQL Server,74
Game Developer,C++;C#;Unity;Unreal Engine;Mathematics;3D Graphics;Git,Unity + C# + Unreal Engine + C++,68
Embedded Systems Engineer,C;C++;Electronics;Microcontrollers;RTOS;Linux;IoT,C + C++ + ARM Cortex + FreeRTOS + Arduino,71
Business Intelligence Developer,SQL;Data Warehousing;Power BI;Tableau;ETL;Data Analysis;Excel,SQL Server + SSIS + Power BI + Tableau,80
NLP Engineer,Python;NLP;Machine Learning;Deep Learning;PyTorch;Hugging Face;APIs,Python + Hugging Face Transformers + spaCy + FastAPI,83
Computer Vision Engineer,Python;Computer Vision;Deep Learning;OpenCV;PyTorch;Mathematics;C++,Python + OpenCV + PyTorch + YOLO,79
QA Automation Engineer,Automation;Python;Java;Selenium;Testing;CI/CD;Git,Selenium + PyTest + JUnit + Jenkins,76
Blockchain Developer,Solidity;JavaScript;Cryptography;Smart Contracts;APIs;Git;Security,Solidity + Ethereum + Hardhat + Web3.js,65
"""
TOP_N = 3

# Synonyms so the user's words land on the SAME vocabulary as the dataset.
# ("Web Design" vs "Frontend Development" would otherwise break the similarity maths.)
ALIASES = {
    "ml": "machine learning",
    "ai": "machine learning",
    "dl": "deep learning",
    "cloud": "cloud computing",
    "k8s": "kubernetes",
    "js": "javascript",
    "ts": "typescript",
    "py": "python",
    "postgres": "postgresql",
    "stats": "statistics",
    "maths": "mathematics",
    "math": "mathematics",
    "data viz": "data visualization",
    "visualisation": "data visualization",
    "data visualisation": "data visualization",
    "cyber security": "security",
    "cybersecurity": "security",
    "devops": "ci/cd",
    "ci cd": "ci/cd",
    "rest": "apis",
    "api": "apis",
    "rest api": "apis",
    "web design": "ui design",
    "frontend development": "react",
    "natural language processing": "nlp",
    "cv": "computer vision",
    "hacking": "ethical hacking",
    "scripting": "automation",
    "shell": "bash",
    "aws cloud": "aws",
    "microsoft azure": "azure",
    "dsa": "data structures",
    "node": "node.js",
    "nodejs": "node.js",
    "c sharp": "c#",
    "cpp": "c++",
}


# ---------------------------------------------------------------- data loading
def normalise(term):
    """Lower-case, trim and resolve synonyms so every term uses one vocabulary."""
    term = " ".join(term.strip().lower().split())
    return ALIASES.get(term, term)


def load_roles(path=DATASET):
    """Read raw_skills.csv -> list of role dicts (each role is an 'item')."""
    roles = []
    if not os.path.exists(path):
        try:
            with open(path, "w", newline="", encoding="utf-8") as f:
                f.write(DEFAULT_DATA)
            print(f"[info] raw_skills.csv not found - created it at {path}")
        except OSError:
            print("[info] raw_skills.csv not found - using built-in dataset")
    if os.path.exists(path):
        with open(path, newline="", encoding="utf-8") as f:
            text = f.read()
    else:
        text = DEFAULT_DATA
    for row in csv.DictReader(io.StringIO(text)):
        skills = [normalise(s) for s in row["skills"].split(";") if s.strip()]
        roles.append({
            "role": row["role"],
            "skills": skills,
            "display": {normalise(s): s.strip() for s in row["skills"].split(";")},
            "stack": row["tech_stack"],
            "demand": int(row["demand_score"]),
        })
    return roles


# ---------------------------------------------------------------- TF-IDF maths
def compute_idf(roles):
    """IDF = log(Total documents / Documents containing term t)."""
    n_docs = len(roles)
    doc_freq = {}
    for r in roles:
        for term in set(r["skills"]):
            doc_freq[term] = doc_freq.get(term, 0) + 1
    return {term: math.log(n_docs / df) for term, df in doc_freq.items()}


def tfidf_vector(weighted_terms, idf):
    """
    TF = (weight of term t in document d) / (total weight in document d)
    TF-IDF = TF * IDF.   Returns a sparse vector {term: weight}.
    """
    total = sum(weighted_terms.values())
    if total == 0:
        return {}
    return {t: (w / total) * idf[t] for t, w in weighted_terms.items() if t in idf}


def cosine_similarity(a, b):
    """cos(theta) = (A . B) / (||A|| * ||B||)  - result is 0..1 for TF-IDF vectors."""
    dot = sum(a[t] * b.get(t, 0.0) for t in a)
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


# ---------------------------------------------------------------- the engine
class TechStackRecommender:
    def __init__(self, path=DATASET):
        self.roles = load_roles(path)
        self.idf = compute_idf(self.roles)
        self.vocabulary = sorted(self.idf)
        for r in self.roles:
            r["vector"] = tfidf_vector({s: 1 for s in r["skills"]}, self.idf)

    def match_skill(self, raw):
        """Map one user term onto the dataset vocabulary (exact, alias, or close typo)."""
        term = normalise(raw)
        if term in self.idf:
            return term
        close = get_close_matches(term, self.vocabulary, n=1, cutoff=0.8)
        return close[0] if close else None

    def build_profile(self, user_skills):
        """user_skills: {raw_term: rating}. Returns (profile_vector, recognised, unknown)."""
        weights, recognised, unknown = {}, {}, []
        for raw, rating in user_skills.items():
            term = self.match_skill(raw)
            if term is None:
                unknown.append(raw)
            else:
                weights[term] = weights.get(term, 0) + rating
                recognised[raw] = term
        return tfidf_vector(weights, self.idf), recognised, unknown

    def recommend(self, user_skills, top_n=TOP_N):
        profile, recognised, unknown = self.build_profile(user_skills)

        # Step 2 - Scoring: loop over every item and store its cosine score
        scored = []
        for r in self.roles:
            score = cosine_similarity(profile, r["vector"])
            scored.append((score, r))

        # Cold start: nothing usable in the profile -> trending fallback
        cold_start = not profile or all(s == 0 for s, _ in scored)
        if cold_start:
            ranked = sorted(self.roles, key=lambda r: r["demand"], reverse=True)
            return {"cold_start": True, "recognised": recognised, "unknown": unknown,
                    "results": [(0.0, r) for r in ranked[:top_n]]}

        # Step 3 - Sorting (descending score; demand breaks ties)
        scored.sort(key=lambda x: (x[0], x[1]["demand"]), reverse=True)
        # Step 4 - Filtering: keep only the Top-N
        return {"cold_start": False, "recognised": recognised, "unknown": unknown,
                "results": scored[:top_n]}


# ---------------------------------------------------------------- user interface
def parse_entry(entry):
    """'Python:5' -> ('Python', 5); 'Python' -> ('Python', 3)."""
    if ":" in entry:
        name, _, rating = entry.rpartition(":")
        if rating.strip().isdigit():
            return name.strip(), max(1, min(5, int(rating)))
    return entry.strip(), 3


def get_user_skills():
    print("\nEnter your skills / interests separated by commas (minimum 3).")
    print("Optional: rate each one 1-5 for how much you like it, e.g.  Python:5, Cloud:3, Automation:4")
    while True:
        raw = input("\nYour skills > ").strip()
        if raw.lower() in {"q", "quit", "exit"}:
            return None
        entries = [e for e in raw.split(",") if e.strip()]
        skills = {}
        for e in entries:
            name, rating = parse_entry(e)
            if name:
                skills[name] = rating
        if len(skills) >= MIN_INPUTS:
            return skills
        print(f"  Please enter at least {MIN_INPUTS} different skills "
              f"(you entered {len(skills)}).")


def bar(score, width=20):
    filled = round(score * width)
    return "#" * filled + "-" * (width - filled)


def show_results(engine, output):
    if output["recognised"]:
        mapped = ", ".join(f"{k} -> {v}" if k.strip().lower() != v else v
                           for k, v in output["recognised"].items())
        print(f"\nRecognised skills: {mapped}")
    if output["unknown"]:
        print(f"Not in dataset (ignored): {', '.join(output['unknown'])}")

    if output["cold_start"]:
        print("\nNo overlap with the dataset yet (cold start).")
        print("Showing the most in-demand roles instead:\n")
        for i, (_, r) in enumerate(output["results"], 1):
            print(f"  {i}. {r['role']}  (demand {r['demand']}/100)")
            print(f"     Stack: {r['stack']}")
        return

    user_terms = set(output["recognised"].values())
    print(f"\nTop {len(output['results'])} career paths for you:\n")
    for i, (score, r) in enumerate(output["results"], 1):
        have = [r["display"][s] for s in r["skills"] if s in user_terms]
        # skills to learn next, most distinctive (highest IDF) first
        missing = sorted((s for s in r["skills"] if s not in user_terms),
                         key=lambda s: engine.idf[s], reverse=True)
        print(f"  {i}. {r['role']:<32} {score * 100:5.1f}% match  [{bar(score)}]")
        print(f"     You have : {', '.join(have) if have else '-'}")
        print(f"     Learn next: {', '.join(r['display'][s] for s in missing[:4])}")
        print(f"     Tech stack: {r['stack']}\n")


def main():
    engine = TechStackRecommender()
    print("=" * 64)
    print("  TECH STACK RECOMMENDER  |  DecodeLabs AI Project 3")
    print(f"  {len(engine.roles)} job roles, {len(engine.vocabulary)} unique skills loaded")
    print("  TF-IDF + Cosine Similarity  |  type 'q' to quit")
    print("=" * 64)
    while True:
        skills = get_user_skills()
        if skills is None:
            print("Goodbye!")
            break
        show_results(engine, engine.recommend(skills))
        again = input("Try another set of skills? (y/n) > ").strip().lower()
        if again not in {"y", "yes"}:
            print("Goodbye!")
            break


if __name__ == "__main__":
    main()
