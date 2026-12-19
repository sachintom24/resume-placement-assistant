"""
nlp_engine.py
Deep NLP intelligence engine for Resume Analysis:
- Contact & Profile parsing (Email, Phone, LinkedIn, GitHub, Experience)
- Multi-domain Skill Extraction & Gap Analysis
- ATS Compatibility & Optimization Scoring
- Explainable AI (XAI) keyword feature attribution
- Prediction & Top-N matching
"""

import re
import joblib
import numpy as np
import pandas as pd

# Comprehensive Skill Taxonomy across 20 Domains + Soft Skills
SKILL_TAXONOMY = {
    "Data Scientist": [
        "python", "r", "sql", "pandas", "numpy", "scipy", "scikit-learn", "tensorflow", "pytorch",
        "keras", "data analysis", "data visualization", "matplotlib", "seaborn", "regression",
        "classification", "clustering", "feature engineering", "model evaluation", "jupyter",
        "a/b testing", "hypothesis testing", "big data", "spark", "nlp", "natural language processing",
        "predictive modeling", "data mining", "neural networks", "time series", "time series analysis",
        "data wrangling", "llms", "genai", "xgboost", "lightgbm", "mlflow", "aws", "gcp", "docker",
        "git", "deep learning", "machine learning", "statistics", "mathematics"
    ],
    "Web Developer": [
        "html", "html5", "css", "css3", "javascript", "typescript", "react", "react.js", "angular",
        "vue", "vue.js", "node.js", "nodejs", "express", "express.js", "rest api", "graphql",
        "mongodb", "mysql", "postgresql", "responsive design", "bootstrap", "tailwind css", "tailwind",
        "git", "github", "webpack", "vite", "redux", "frontend", "backend", "full stack",
        "json", "ajax", "authentication", "jwt", "ui/ux", "next.js", "sass", "prisma", "websockets",
        "jest", "ci/cd", "docker"
    ],
    "Machine Learning Engineer": [
        "python", "tensorflow", "pytorch", "keras", "scikit-learn", "deep learning", "neural networks",
        "computer vision", "nlp", "model deployment", "mlops", "docker", "kubernetes", "ci/cd",
        "aws", "azure", "gcp", "model optimization", "hyperparameter tuning", "feature engineering",
        "data pipelines", "flask", "fastapi", "rest api", "model monitoring", "git", "triton",
        "onnx", "huggingface", "transformers", "langchain", "vector dbs", "distributed training",
        "ray", "linear algebra"
    ],
    "Android Developer": [
        "kotlin", "java", "android studio", "android sdk", "jetpack compose", "xml", "gradle",
        "sqlite", "firebase", "rest api", "json", "material design", "mvvm", "mvc", "mvi",
        "retrofit", "recyclerview", "push notifications", "google play store", "mobile ui",
        "coroutines", "flow", "room database", "room", "dagger hilt", "hilt", "koin", "glide",
        "coil", "unit testing", "junit", "proguard"
    ],
    "Data Analyst": [
        "sql", "excel", "power bi", "tableau", "python", "pandas", "data visualization",
        "data cleaning", "statistics", "reporting", "dashboards", "pivot tables", "vlookup",
        "google sheets", "kpi", "business intelligence", "etl", "data modeling", "a/b testing",
        "descriptive statistics", "trend analysis", "snowflake", "bigquery", "alteryx", "looker",
        "data warehousing", "dax", "power query"
    ],
    "DevOps Engineer": [
        "docker", "kubernetes", "jenkins", "ci/cd", "aws", "azure", "gcp", "terraform", "ansible",
        "linux", "bash", "shell scripting", "git", "github actions", "gitlab ci", "monitoring",
        "prometheus", "grafana", "infrastructure as code", "iac", "cloud computing", "networking",
        "security", "automation", "container orchestration", "helm", "argocd", "vault", "nginx",
        "sre", "site reliability engineering", "devsecops"
    ],
    "Java Developer": [
        "java", "spring", "spring boot", "spring mvc", "hibernate", "jpa", "rest api", "microservices",
        "maven", "gradle", "sql", "mysql", "postgresql", "oracle", "junit", "mockito", "multithreading",
        "oop", "object oriented programming", "design patterns", "git", "agile", "scrum", "kafka",
        "rabbitmq", "redis", "docker", "kubernetes", "jenkins"
    ],
    "Business Analyst": [
        "requirements gathering", "sql", "excel", "business process modeling", "bpmn", "data analysis",
        "stakeholder management", "documentation", "use cases", "user stories", "agile", "scrum",
        "jira", "confluence", "reporting", "dashboards", "power bi", "tableau", "gap analysis",
        "swot analysis", "financial analysis", "process improvement", "uat", "brd", "frd", "wireframing"
    ],
    "Network Engineer": [
        "networking", "ccna", "ccnp", "tcp/ip", "routing", "switching", "firewall", "vpn",
        "lan", "wan", "vlan", "network security", "cisco", "juniper", "wireshark", "subnetting",
        "dns", "dhcp", "troubleshooting", "bgp", "ospf", "ipsec", "palo alto", "fortinet",
        "sd-wan", "network automation", "python", "ansible", "load balancer", "f5", "mpls"
    ],
    "HR Recruiter": [
        "recruitment", "talent acquisition", "sourcing", "interviewing", "onboarding", "hrms",
        "applicant tracking system", "ats", "employee relations", "payroll", "compensation",
        "benefits", "performance management", "hr policies", "labor law compliance", "screening",
        "candidate assessment", "linkedin recruiting", "job posting", "salary negotiation",
        "employer branding", "boolean search", "workday", "greenhouse", "lever"
    ],
    "Marketing Manager": [
        "marketing strategy", "digital marketing", "seo", "sem", "content marketing",
        "social media marketing", "brand management", "market research", "google analytics",
        "google ads", "facebook ads", "email marketing", "campaign management",
        "marketing automation", "hubspot", "crm", "product marketing", "competitor analysis",
        "budget management", "public relations", "copywriting", "influencer marketing",
        "growth marketing", "a/b testing", "kpi", "roi analysis", "communication", "leadership"
    ],
    "Financial Analyst": [
        "financial modeling", "financial analysis", "excel", "valuation", "forecasting",
        "budgeting", "variance analysis", "financial statements", "accounting", "gaap", "ifrs",
        "risk analysis", "investment analysis", "equity research", "dcf", "ratio analysis",
        "sql", "power bi", "tableau", "bloomberg terminal", "vba", "financial reporting",
        "cost analysis", "capital budgeting", "cash flow analysis", "audit", "taxation"
    ],
    "Mechanical Engineer": [
        "autocad", "solidworks", "catia", "ansys", "creo", "cad", "cam", "gd&t",
        "thermodynamics", "fluid mechanics", "machine design", "manufacturing processes",
        "cnc machining", "finite element analysis", "fea", "hvac", "product design",
        "prototyping", "quality control", "six sigma", "lean manufacturing", "material science",
        "mechanical design", "plc", "robotics", "3d printing", "project management"
    ],
    "Civil Engineer": [
        "autocad", "staad pro", "revit", "structural analysis", "construction management",
        "surveying", "site supervision", "concrete technology", "estimation and costing",
        "building codes", "project planning", "primavera", "ms project",
        "geotechnical engineering", "quantity surveying", "structural design", "civil 3d",
        "etabs", "highway engineering", "environmental engineering", "safety compliance",
        "contract management", "blueprint reading"
    ],
    "Sales Executive": [
        "sales strategy", "lead generation", "cold calling", "negotiation", "crm", "salesforce",
        "account management", "b2b sales", "b2c sales", "client relationship management",
        "sales forecasting", "pipeline management", "closing deals",
        "customer relationship management", "upselling", "cross-selling",
        "territory management", "sales presentations", "market analysis",
        "target achievement", "communication", "networking"
    ],
    "Content Writer": [
        "content writing", "copywriting", "seo writing", "blogging", "editing", "proofreading",
        "content strategy", "creative writing", "technical writing", "wordpress", "grammar",
        "storytelling", "social media content", "keyword research",
        "content management systems", "cms", "adobe", "research skills", "ghostwriting",
        "script writing", "email copywriting", "brand voice", "ai writing tools"
    ]
}

# Healthcare and additional engineering domains
SKILL_TAXONOMY.update({
    "Staff Nurse": [
        "patient care", "vital signs", "vital signs monitoring", "iv cannulation", "medication administration",
        "wound dressing", "basic life support", "bls", "acls", "icu nursing", "infection control",
        "electronic medical records", "catheterization", "patient assessment", "care plans",
        "emergency nursing", "triage", "ventilator care", "sterile technique", "patient education",
        "phlebotomy", "post-operative care", "nursing documentation", "pediatric nursing",
        "maternal and newborn care", "clinical handover", "sbar"
    ],
    "Pharmacist": [
        "dispensing", "prescription verification", "drug interactions", "pharmacology", "clinical pharmacy",
        "pharmacovigilance", "adverse drug reaction", "inventory management", "good pharmacy practice",
        "patient counselling", "drugs and cosmetics act", "quality assurance", "gmp", "formulation",
        "medication reconciliation", "cold chain", "pharmaceutical analysis", "regulatory affairs",
        "pharmacy management software"
    ],
    "Electrical Engineer": [
        "power systems", "autocad electrical", "etap", "matlab", "switchgear", "transformers",
        "protection relays", "load flow analysis", "short circuit analysis", "electrical machines",
        "motor control", "plc", "scada", "earthing design", "cable sizing", "single line diagrams",
        "substation", "power electronics", "renewable energy", "solar pv", "energy audit",
        "testing and commissioning", "ht/lt panels"
    ],
    "Electronics Engineer": [
        "embedded c", "microcontrollers", "arm cortex", "arduino", "raspberry pi", "pcb design",
        "altium designer", "verilog", "vhdl", "fpga", "analog circuit design", "digital electronics",
        "signal processing", "rtos", "i2c", "spi", "uart", "oscilloscope", "iot", "circuit simulation",
        "cadence", "wireless communication", "firmware development"
    ],
})

SOFT_SKILLS = [
    "leadership", "communication", "teamwork", "problem solving", "critical thinking",
    "collaboration", "adaptability", "time management", "project management", "agile", "scrum"
]

def clean_text_for_nlp(text: str) -> str:
    """Clean text while preserving C++, C#, .NET, CI/CD, Node.js."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"\bci/cd\b", "cicd", text)
    text = re.sub(r"[^a-z0-9+.#_ \n]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def extract_contact_info(raw_text: str) -> dict:
    """Extract candidate contact details and resume metadata."""
    email_match = re.search(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", raw_text)
    # Indian mobile numbers (+91 98450 11223, 9845011223) first, then the generic 3-3-4 pattern
    phone_match = (re.search(r"(?:\+?91[-.\s]?)?[6-9]\d{4}[-.\s]?\d{5}\b", raw_text)
                   or re.search(r"(\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}", raw_text))
    linkedin_match = re.search(r"(?:https?://)?(?:www\.)?linkedin\.com/in/[a-zA-Z0-9_-]+", raw_text, re.IGNORECASE)
    github_match = re.search(r"(?:https?://)?(?:www\.)?github\.com/[a-zA-Z0-9_-]+", raw_text, re.IGNORECASE)

    # Years of experience estimation
    exp_matches = re.findall(r"(\d+)\+?\s*(?:years?|yrs?)(?:\s+of)?\s+experience", raw_text, re.IGNORECASE)
    estimated_exp = None
    if exp_matches:
        try:
            estimated_exp = max(int(x) for x in exp_matches)
        except Exception:
            estimated_exp = None

    # Candidate Name heuristic (first non-empty line usually)
    first_lines = [line.strip() for line in raw_text.split("\n") if line.strip()]
    candidate_name = first_lines[0] if first_lines and len(first_lines[0].split()) <= 4 else "Candidate"

    return {
        "name": candidate_name,
        "email": email_match.group(0) if email_match else None,
        "phone": phone_match.group(0) if phone_match else None,
        "linkedin": linkedin_match.group(0) if linkedin_match else None,
        "github": github_match.group(0) if github_match else None,
        "estimated_experience_years": estimated_exp
    }

def detect_sections(raw_text: str) -> dict:
    """Detect key resume sections for ATS compliance check."""
    text_lower = raw_text.lower()
    sections = {
        "Summary / Objective": bool(re.search(r"\b(summary|objective|profile|about me|overview)\b", text_lower)),
        "Skills / Proficiencies": bool(re.search(r"\b(skills|proficiencies|technologies|technical stack|competencies)\b", text_lower)),
        "Work Experience": bool(re.search(r"\b(experience|employment|work history|professional background)\b", text_lower)),
        "Projects": bool(re.search(r"\b(projects|key projects|academic projects|portfolio)\b", text_lower)),
        "Education": bool(re.search(r"\b(education|academic|degree|university|college|b\.s|b\.tech|m\.s|m\.b\.a)\b", text_lower)),
        "Certifications": bool(re.search(r"\b(certifications?|accreditations?|licenses?)\b", text_lower)),
    }
    return sections

def extract_skills(raw_text: str, target_category: str = None) -> dict:
    """Extract skills found in resume and perform gap analysis against target/predicted role."""
    cleaned = clean_text_for_nlp(raw_text)
    words_set = set(cleaned.split())

    found_skills_by_cat = {}
    all_found_skills = set()

    for cat, skills_list in SKILL_TAXONOMY.items():
        cat_matches = []
        for skill in skills_list:
            skill_clean = clean_text_for_nlp(skill)
            if " " in skill_clean:
                if re.search(r"\b" + re.escape(skill_clean) + r"\b", cleaned):
                    cat_matches.append(skill)
                    all_found_skills.add(skill)
            else:
                if skill_clean in words_set:
                    cat_matches.append(skill)
                    all_found_skills.add(skill)
        if cat_matches:
            found_skills_by_cat[cat] = sorted(list(set(cat_matches)))

    # Soft skills
    found_soft_skills = []
    for s in SOFT_SKILLS:
        if re.search(r"\b" + re.escape(s) + r"\b", cleaned):
            found_soft_skills.append(s.title())

    # Target category gap analysis
    matched_target_skills = []
    missing_target_skills = []
    if target_category and target_category in SKILL_TAXONOMY:
        expected = SKILL_TAXONOMY[target_category]
        for skill in expected:
            skill_clean = clean_text_for_nlp(skill)
            is_present = (skill_clean in words_set) if " " not in skill_clean else bool(re.search(r"\b" + re.escape(skill_clean) + r"\b", cleaned))
            if is_present:
                matched_target_skills.append(skill)
            else:
                missing_target_skills.append(skill)

    return {
        "all_found_skills": sorted(list(all_found_skills)),
        "found_by_category": found_skills_by_cat,
        "soft_skills": found_soft_skills,
        "matched_target_skills": sorted(matched_target_skills),
        "missing_target_skills": sorted(missing_target_skills)
    }

def calculate_ats_score(raw_text: str, category: str, confidence: float, skills_analysis: dict) -> dict:
    """
    Calculate Applicant Tracking System (ATS) score (0-100) and actionable tips.
    Breakdown:
    - Prediction Confidence / Domain Match: 30 pts
    - Skills Coverage for Role: 30 pts
    - Section Completeness: 25 pts (5 pts per major section)
    - Contact Info Completeness: 15 pts (5 pts each for Email, Phone, LinkedIn/GitHub)
    """
    contact = extract_contact_info(raw_text)
    sections = detect_sections(raw_text)

    # 1. Domain match score (0-30)
    domain_score = min(30.0, float(confidence) * 30.0)

    # 2. Skills coverage (0-30)
    matched_skills = skills_analysis.get("matched_target_skills", [])
    expected_skills = SKILL_TAXONOMY.get(category, [])
    if expected_skills:
        skill_coverage_ratio = len(matched_skills) / max(1, min(15, len(expected_skills)))
        skills_score = min(30.0, skill_coverage_ratio * 30.0)
    else:
        skills_score = 20.0

    # 3. Section completeness (0-25)
    core_sections = ["Summary / Objective", "Skills / Proficiencies", "Work Experience", "Projects", "Education"]
    sections_present = sum(1 for s in core_sections if sections.get(s, False))
    section_score = (sections_present / len(core_sections)) * 25.0

    # 4. Contact info (0-15)
    contact_score = 0.0
    if contact.get("email"):
        contact_score += 5.0
    if contact.get("phone"):
        contact_score += 5.0
    if contact.get("linkedin") or contact.get("github"):
        contact_score += 5.0

    total_score = round(domain_score + skills_score + section_score + contact_score)
    total_score = max(10, min(100, total_score))

    # Recommendations
    recommendations = []
    if not contact.get("email"):
        recommendations.append("Add a professional email address at the top of the resume.")
    if not contact.get("phone"):
        recommendations.append("Include a contact phone number.")
    if not (contact.get("linkedin") or contact.get("github")):
        recommendations.append("Add a LinkedIn profile or GitHub portfolio link.")

    for s in core_sections:
        if not sections.get(s, False):
            recommendations.append(f"Add a distinct '{s}' section header for ATS parsing.")

    if len(skills_analysis.get("missing_target_skills", [])) > 0:
        top_missing = skills_analysis.get("missing_target_skills", [])[:5]
        recommendations.append(f"Incorporate missing core skills for {category}: {', '.join(top_missing)}.")

    if len(raw_text.split()) < 150:
        recommendations.append("Resume appears too short (< 150 words). Elaborate on your accomplishments and responsibilities.")

    return {
        "total_score": total_score,
        "domain_score": round(domain_score, 1),
        "skills_score": round(skills_score, 1),
        "section_score": round(section_score, 1),
        "contact_score": round(contact_score, 1),
        "recommendations": recommendations,
        "sections": sections,
        "contact": contact
    }

def explain_prediction(model, vectorizer, label_encoder, cleaned_text: str, predicted_category: str, top_k: int = 10) -> list:
    """
    Explainable AI (XAI): Compute top contributing TF-IDF tokens driving the
    classification toward the predicted category.
    """
    try:
        class_idx = list(label_encoder.classes_).index(predicted_category)
        coef = model.coef_[class_idx]
        X = vectorizer.transform([cleaned_text])
        feature_names = vectorizer.get_feature_names_out()

        # Non-zero entries in sparse vector
        row, col = X.nonzero()
        contributions = []
        for idx in col:
            tfidf_val = X[0, idx]
            weight = coef[idx]
            impact = tfidf_val * weight
            if impact > 0:
                contributions.append((feature_names[idx], float(impact)))

        contributions.sort(key=lambda x: x[1], reverse=True)
        return contributions[:top_k]
    except Exception:
        return []

def predict_categories(model, vectorizer, label_encoder, cleaned_text: str, top_n: int = 5) -> list:
    """Predict top-N categories with calibrated probabilities."""
    X = vectorizer.transform([cleaned_text])
    probs = model.predict_proba(X)[0]
    n = min(top_n, len(probs))
    top_indices = np.argsort(probs)[::-1][:n]
    results = [(label_encoder.classes_[i], float(probs[i])) for i in top_indices]
    return results

def get_all_category_probabilities(model, vectorizer, label_encoder, cleaned_text: str) -> dict:
    """Get full probability distribution across all categories for radar chart."""
    X = vectorizer.transform([cleaned_text])
    probs = model.predict_proba(X)[0]
    return {label_encoder.classes_[i]: float(probs[i]) for i in range(len(probs))}
