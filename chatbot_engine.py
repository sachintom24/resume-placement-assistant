"""
chatbot_engine.py
Placement & Career Guidance Chatbot (offline, no external API needed).

Capabilities
------------
- Placement schedules (upcoming drives, registration deadlines, per-company filter)
- Company details (about, roles, CTC, selection rounds, locations)
- Eligibility criteria + personal eligibility check (CGPA / backlogs / branch)
- Interview preparation tips (aptitude, coding, technical, HR, GD, per company, per role)
- Resume-aware personalisation: uses the role predicted by the resume classifier

How it works
------------
1. Intent detection : TF-IDF (unigram+bigram) cosine similarity against example
                      utterances, combined with high-precision keyword rules.
2. Entity extraction: company, job role, topic, CGPA, percentage, backlogs, branch.
3. Conversation state: remembers the last company/role and the user's academic
                      profile, so follow-ups like "am I eligible?" just work.

All data lives in data/placement_data.json so a placement cell can edit it
without touching the code.

Usage
-----
    from chatbot_engine import PlacementChatbot
    bot = PlacementChatbot()
    state = bot.new_state(resume_role="Data Scientist")
    reply = bot.respond("When is the next drive?", state)
    print(reply["text"], reply["suggestions"])
"""

import os
import re
import csv
import json
import datetime as dt
from urllib.parse import quote as _urlquote

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import live_jobs

KB_PATH = "data/placement_data.json"
JOB_DESC_FILENAME = "job_descriptions.csv"

# -----------------------------------------------------------------------------
# Intent training examples (used by the TF-IDF similarity classifier)
# -----------------------------------------------------------------------------
INTENT_EXAMPLES = {
    "greeting": ["hi", "hello", "hey", "hii", "good morning", "good afternoon", "good evening", "namaste"],
    "thanks": ["thanks", "thank you", "thanks a lot", "great thanks", "ok thanks", "appreciate it", "got it thanks"],
    "help": ["help", "what can you do", "how can you help me", "what are your features", "show options", "menu"],
    "schedule": [
        "placement schedule", "upcoming placement drives", "when is the next drive",
        "which companies are visiting campus", "drive dates", "when is the tcs drive",
        "campus recruitment calendar", "registration deadline", "last date to register",
        "who is coming this month", "placement calendar", "next company visiting",
    ],
    "company_info": [
        "tell me about company", "company details", "about tcs", "what does infosys do",
        "details of amazon", "which roles does wipro hire for", "package offered",
        "what is the salary ctc", "how much does the company pay", "selection process rounds",
        "hiring process of company", "company profile", "job locations",
    ],
    "eligibility": [
        "eligibility criteria", "am i eligible", "minimum cgpa required", "backlogs allowed",
        "eligibility for amazon", "criteria to sit for placement", "can i apply with backlogs",
        "cutoff percentage", "which branches are eligible", "can i sit for the drive",
    ],
    "interview_tips": [
        "interview preparation tips", "how to prepare for interview", "tips for technical interview",
        "hr interview questions", "how to crack placements", "aptitude preparation",
        "group discussion tips", "coding round preparation", "common interview questions",
        "how to prepare for campus placement", "interview advice", "what to expect in interview",
    ],
    "recommend": [
        "which companies suit my resume", "recommend companies for me", "where can i apply",
        "companies matching my profile", "which company should i target", "best companies for my skills",
        "suggest companies for me", "which drives should i attend",
    ],
    "role_prep": [
        "what skills should i learn for this role", "how to become a data scientist",
        "how to prepare for web developer role", "interview questions for devops engineer",
        "roadmap for android developer", "career guidance", "career advice", "what should i study for this job",
    ],
    "live_jobs": [
        "latest job openings", "current openings", "live jobs", "jobs available right now",
        "new vacancies", "fresher jobs this week", "job openings for nurses", "recent job postings",
    ],
    "list_companies": [
        "list all companies", "which companies are available", "show all companies",
        "companies hiring", "which companies hire data analysts", "who is recruiting",
    ],
}

# -----------------------------------------------------------------------------
# Entity dictionaries
# -----------------------------------------------------------------------------
ROLE_ALIASES = {
    "Data Scientist": ["data scientist", "data science"],
    "Web Developer": ["web developer", "web development", "web dev", "frontend", "front end", "full stack", "fullstack", "react developer"],
    "Machine Learning Engineer": ["machine learning engineer", "ml engineer", "machine learning", "mlops"],
    "Android Developer": ["android developer", "android", "mobile developer", "kotlin developer"],
    "Data Analyst": ["data analyst", "data analytics", "bi analyst"],
    "DevOps Engineer": ["devops engineer", "devops", "cloud engineer", "site reliability"],
    "Java Developer": ["java developer", "java", "spring boot developer", "backend developer"],
    "Business Analyst": ["business analyst"],
    "Network Engineer": ["network engineer", "networking", "ccna"],
    "HR Recruiter": ["hr recruiter", "recruiter", "talent acquisition", "recruitment"],
    "Marketing Manager": ["marketing manager", "digital marketing", "marketing", "brand manager", "growth marketing"],
    "Financial Analyst": ["financial analyst", "finance analyst", "finance", "fp&a"],
    "Mechanical Engineer": ["mechanical engineer", "mechanical engineering", "design engineer", "manufacturing engineer"],
    "Civil Engineer": ["civil engineer", "civil engineering", "structural engineer", "site engineer"],
    "Sales Executive": ["sales executive", "sales", "business development executive", "account executive"],
    "Content Writer": ["content writer", "copywriter", "content writing", "copywriting"],
    "Staff Nurse": ["staff nurse", "registered nurse", "icu nurse", "clinical nurse", "nurse", "nursing", "gnm", "bsc nursing"],
    "Pharmacist": ["pharmacist", "clinical pharmacist", "pharmacy", "pharmacovigilance", "drug safety"],
    "Electrical Engineer": ["electrical engineer", "electrical engineering", "power engineer", "power systems engineer"],
    "Electronics Engineer": ["electronics engineer", "electronics engineering", "embedded engineer", "embedded systems", "vlsi", "hardware engineer", "firmware engineer"],
}

TOPIC_PATTERNS = {
    "aptitude": r"aptitude|quant|reasoning|verbal",
    "coding": r"coding|\bdsa\b|leetcode|algorithm|data structures|programming round",
    "technical": r"technical|core subjects|\bcs fundamentals\b",
    # Negative lookahead avoids matching the bare "hr" inside role/company
    # mentions like "hr recruiter" or "hr executive" - those are entities,
    # not a request for the HR-interview topic.
    "hr": r"\bhr\b(?!\s*(?:recruiter|executive|manager))|behaviou?r|tell me about yourself|self.?intro|strengths|weakness",
    "group discussion": r"\bgd\b|group discussion",
    "resume": r"\bresume\b|\bcv\b",
    "day_before": r"day before|last minute|checklist|what to carry|what to wear|dress code",
}

BRANCH_PATTERNS = {
    "CSE": r"\bcse\b|computer science",
    "IT": r"information technology|\bit (?:branch|department|dept|student)|(?:branch|dept|department|from|studying|tech|b\.tech)\s*(?:is\s+|in\s+)?it\b",
    "ECE": r"\bece\b|electronics and comm|electronics & comm",
    "EEE": r"\beee\b|electrical(?!\s+engineer)",
    "Mechanical": r"\bmech\b|mechanical(?!\s+engineer)",
    "Civil": r"\bcivil\b(?!\s+engineer)",
    "MCA": r"\bmca\b",
    "Nursing": r"b\.?\s?sc\.?\s*nursing|\bgnm\b|nursing\s+(?:student|branch|course|graduate)|(?:studying|study|from|doing|branch is)\s+nursing",
    "Pharmacy": r"\bb\.?\s?pharm|\bd\.?\s?pharm|\bpharm\.?\s?d\b|(?:studying|study|from|doing|branch is)\s+pharmacy",
}

TOPIC_TITLES = {
    "aptitude": "Aptitude & Reasoning",
    "coding": "Coding / DSA Rounds",
    "technical": "Technical Interview",
    "hr": "HR & Behavioural Interview",
    "group discussion": "Group Discussion",
    "resume": "Resume Tips",
    "day_before": "Day-Before Checklist",
}

MAX_TABLE_ROWS = 8


class PlacementChatbot:
    """Rule + TF-IDF hybrid chatbot over a JSON placement knowledge base."""

    def __init__(self, kb_path: str = KB_PATH, today: dt.date = None, job_desc_path: str = None,
                 live_search=None):
        with open(kb_path, "r", encoding="utf-8") as f:
            self.kb = json.load(f)
        self._today_override = today
        # Called as live_search(role_or_query) -> live_jobs.LiveResult. Injectable so tests run offline.
        self.live_search = live_search or live_jobs.search_jobs
        self.companies = {c["name"]: c for c in self.kb["companies"]}

        # Role -> list of matching/required skills, sourced from job_descriptions.csv
        # so the chatbot's skill recommendations always stay in sync with the
        # taxonomy used by the classifier and the ATS skill-gap analysis.
        self._job_desc_path = job_desc_path or self._resolve_job_desc_path(kb_path)
        self.role_skills = self._load_role_skills(self._job_desc_path)

        self._company_patterns = []
        for c in self.kb["companies"]:
            names = sorted({c["name"].lower(), *[a.lower() for a in c.get("aliases", [])]}, key=len, reverse=True)
            pattern = re.compile(r"\b(?:" + "|".join(re.escape(n) for n in names) + r")\b")
            self._company_patterns.append((c["name"], pattern))

        self._role_patterns = []
        for role, aliases in ROLE_ALIASES.items():
            names = sorted({role.lower(), *aliases}, key=len, reverse=True)
            # Allow an optional trailing "s" (or "es") so plural mentions like
            # "data analysts", "civil engineers", "content writers" are still
            # recognised as the underlying singular role.
            alt = "|".join(re.escape(n) + (r"e?s?" if not n.endswith("s") else "") for n in names)
            pattern = re.compile(r"\b(?:" + alt + r")\b")
            self._role_patterns.append((role, pattern))

        self._build_intent_model()

    @property
    def today(self) -> dt.date:
        """Current date (re-evaluated on each call so long-running servers stay accurate)."""
        return self._today_override or dt.date.today()

    # ------------------------------------------------------------------
    # Conversation state
    # ------------------------------------------------------------------
    @staticmethod
    def new_state(resume_role: str = None, resume_matched_skills: list = None,
                  resume_missing_skills: list = None) -> dict:
        return {
            "profile": {},
            "last_company": None,
            "last_role": None,
            "resume_role": resume_role,
            # Populated by app.py from the Skill Gap Analysis on the resume tab,
            # so the chatbot can prioritise the *actual* skills this candidate
            # is missing, instead of always showing the generic list.
            "resume_matched_skills": resume_matched_skills or [],
            "resume_missing_skills": resume_missing_skills or [],
        }

    # ------------------------------------------------------------------
    # job_descriptions.csv resolution / loading
    # ------------------------------------------------------------------
    @staticmethod
    def _resolve_job_desc_path(kb_path: str) -> str:
        """Best-effort lookup of job_descriptions.csv relative to the KB file,
        the module, or the current working directory."""
        kb_dir = os.path.dirname(os.path.abspath(kb_path)) if kb_path else os.getcwd()
        candidates = [
            os.path.join(kb_dir, JOB_DESC_FILENAME),
            os.path.join(os.path.dirname(kb_dir), JOB_DESC_FILENAME),  # kb often sits in data/
            os.path.join(os.path.dirname(os.path.abspath(__file__)), JOB_DESC_FILENAME),
            JOB_DESC_FILENAME,
        ]
        for c in candidates:
            if os.path.exists(c):
                return c
        return candidates[-1]

    @staticmethod
    def _load_role_skills(path: str) -> dict:
        mapping = {}
        if not path or not os.path.exists(path):
            return mapping
        try:
            with open(path, newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    category = (row.get("category") or "").strip()
                    raw_skills = row.get("required_skills") or ""
                    skills = [s.strip() for s in raw_skills.split(",") if s.strip()]
                    if category and skills:
                        mapping[category] = skills
        except (OSError, csv.Error):
            return {}
        return mapping

    # ------------------------------------------------------------------
    # Hyperlink builders (all point to public search pages, so links never
    # go stale even though the chatbot itself is fully offline).
    # ------------------------------------------------------------------
    def _company_link(self, name: str) -> str:
        c = self.companies.get(name)
        query = (c.get("official_portal_query") if c else None) or f"{name} careers official site"
        return f"https://www.google.com/search?q={_urlquote(query)}"

    @staticmethod
    def _linkedin_jobs_link(query: str) -> str:
        return f"https://www.linkedin.com/jobs/search/?keywords={_urlquote(query)}&location=India"

    @staticmethod
    def _naukri_link(query: str) -> str:
        slug = re.sub(r"[^a-z0-9]+", "-", query.lower()).strip("-")
        return f"https://www.naukri.com/{_urlquote(slug)}-jobs"

    @staticmethod
    def _indeed_link(query: str) -> str:
        return f"https://in.indeed.com/jobs?q={_urlquote(query)}"

    @staticmethod
    def _youtube_link(skill: str) -> str:
        return f"https://www.youtube.com/results?search_query={_urlquote(skill + ' full course tutorial')}"

    @staticmethod
    def _coursera_link(skill: str) -> str:
        return f"https://www.coursera.org/search?query={_urlquote(skill)}"

    # ------------------------------------------------------------------
    # Skill recommendations + "learn it here" + "live openings" block,
    # shared by the recommend / role_prep handlers.
    # ------------------------------------------------------------------
    def _skills_and_resources_block(self, role: str, state: dict, limit: int = 8) -> str:
        all_skills = self.role_skills.get(role, [])
        if not all_skills:
            g = self.kb.get("role_guidance", {}).get(role)
            if g:
                all_skills = g.get("focus", [])
        if not all_skills:
            return ""

        missing = []
        if state.get("resume_role") == role:
            missing = [s for s in state.get("resume_missing_skills", []) if s]

        if missing:
            seen = {m.lower() for m in missing}
            remaining = [s for s in all_skills if s.lower() not in seen]
            ordered = (missing + remaining)[:limit]
            header = (f"### Close your skill gap first for **{role}**\n"
                      f"Based on your resume's Skill Gap Analysis, these are the skills to prioritise:")
        else:
            ordered = all_skills[:limit]
            header = f"### Matching skills recruiters look for in **{role}**"

        rows = ["| Skill |  Learn on YouTube |  Learn on Coursera |", "|---|---|---|"]
        for s in ordered:
            rows.append(f"| **{s}** | [Watch tutorials]({self._youtube_link(s)}) | [Browse courses]({self._coursera_link(s)}) |")

        jobs = (f"\n\n **Live job search for {role}:** "
                f"[LinkedIn Jobs]({self._linkedin_jobs_link(role)}) · "
                f"[Naukri]({self._naukri_link(role)}) · "
                f"[Indeed]({self._indeed_link(role)})\n"
                f"*(These open a live, up-to-the-minute search on each site — results aren't stored in this app.)*")

        return header + "\n\n" + "\n".join(rows) + jobs

    # ------------------------------------------------------------------
    # Intent model
    # ------------------------------------------------------------------
    def _build_intent_model(self):
        self._example_texts, self._example_intents = [], []
        for intent, examples in INTENT_EXAMPLES.items():
            for ex in examples:
                self._example_texts.append(ex)
                self._example_intents.append(intent)
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self._example_matrix = self._vectorizer.fit_transform(self._example_texts)

    def _classify_similarity(self, text: str):
        """Return (intent, score) from best cosine similarity to any example."""
        vec = self._vectorizer.transform([text])
        sims = cosine_similarity(vec, self._example_matrix)[0]
        if sims.max() == 0:
            return None, 0.0
        best = int(np.argmax(sims))
        return self._example_intents[best], float(sims[best])

    # ------------------------------------------------------------------
    # Entity extraction
    # ------------------------------------------------------------------
    def find_companies(self, text: str) -> list:
        hits = []
        for name, pattern in self._company_patterns:
            m = pattern.search(text)
            if m:
                hits.append((m.start(), name))
        return [n for _, n in sorted(hits)]

    def find_role(self, text: str):
        best = None
        for role, pattern in self._role_patterns:
            m = pattern.search(text)
            if m and (best is None or (m.end() - m.start()) > best[0]):
                best = (m.end() - m.start(), role)
        return best[1] if best else None

    @staticmethod
    def find_topics(text: str) -> list:
        return [t for t, p in TOPIC_PATTERNS.items() if re.search(p, text)]

    @staticmethod
    def extract_profile(text: str) -> dict:
        """Pull CGPA / percentage / backlogs / branch out of free text."""
        found = {}

        m = (re.search(r"(\d{1,2}(?:\.\d+)?)\s*(?:/\s*10\s*)?(?:cgpa|gpa|cpi)\b", text)
             or re.search(r"(?:cgpa|gpa|cpi)\s*(?:is|of|:|=|-)?\s*(\d{1,2}(?:\.\d+)?)", text))
        if m:
            val = float(m.group(1))
            if 0 < val <= 10:
                found["cgpa"] = val

        m = re.search(r"(\d{2,3}(?:\.\d+)?)\s*(?:%|percent|percentage)", text)
        if m:
            val = float(m.group(1))
            if 0 < val <= 100:
                found["percentage"] = val

        if re.search(r"\b(?:no|zero|0|nil)\s+(?:active\s+|current\s+)?(?:backlogs?|arrears?)\b", text):
            found["backlogs"] = 0
        else:
            m = (re.search(r"(\d+)\s+(?:active\s+|current\s+)?(?:backlogs?|arrears?)\b", text)
                 or re.search(r"(?:backlogs?|arrears?)\s*(?:is|are|:|=)?\s*(\d+)\b", text))
            if m:
                found["backlogs"] = int(m.group(1))

        for branch, pattern in BRANCH_PATTERNS.items():
            if re.search(pattern, text):
                found["branch"] = branch
                break
        return found

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------
    def respond(self, message: str, state: dict = None) -> dict:
        """Return {"text": markdown, "suggestions": [..], "intent": str}."""
        if state is None:
            state = self.new_state()
        text = (message or "").strip().lower()
        if not text:
            return self._reply("Please type a question, for example *\"When is the next placement drive?\"*", [], "empty")

        # Update memory
        state["profile"].update(self.extract_profile(text))
        companies = self.find_companies(text)
        role = self.find_role(text)
        topics = self.find_topics(text)
        if companies:
            state["last_company"] = companies[-1]
        if role:
            state["last_role"] = role

        intent = self._detect_intent(text, companies, role, topics)

        handler = {
            "greeting": self._h_greeting,
            "thanks": self._h_thanks,
            "help": self._h_help,
            "schedule": self._h_schedule,
            "company_info": self._h_company_info,
            "eligibility": self._h_eligibility,
            "interview_tips": self._h_interview_tips,
            "recommend": self._h_recommend,
            "role_prep": self._h_role_prep,
            "list_companies": self._h_list_companies,
            "live_jobs": self._h_live_jobs,
        }.get(intent, self._h_fallback)

        reply = handler(text, state, companies, role, topics)
        reply["intent"] = intent
        return reply

    # ------------------------------------------------------------------
    # Intent detection: keyword rules first, similarity model as backup
    # ------------------------------------------------------------------
    def _detect_intent(self, text, companies, role, topics) -> str:
        words = text.split()
        if len(words) <= 4 and re.match(r"^(hi+|hello+|hey+|namaste|good (morning|afternoon|evening))\b", text):
            return "greeting"
        if re.match(r"^(thanks|thank you|thx|ty)\b", text):
            return "thanks"
        if re.search(r"eligib|cgpa|\bgpa\b|backlog|arrear|cut.?off|criteria|can i (sit|apply|attend)", text):
            return "eligibility"
        if re.search(r"openings?|vacanc|live jobs?|latest jobs?|new jobs?|jobs? (?:available|right now|today|this week)|job postings?|hiring (?:now|today)", text):
            return "live_jobs"
        if re.search(r"schedule|\bdrives?\b|\bplacements?\b|deadline|calendar|upcoming|visiting|when is|when will|last date|coming to campus", text):
            return "schedule"
        if re.search(r"recommend|suit(s|able)?\b|match(es|ing)? (my|me)|where (can|should) i (apply|target)|which compan(y|ies) (should|can) i", text):
            return "recommend"
        if (role or "compan" in text) and re.search(r"compan|hir(e|es|ing)|recruit", text) and not topics:
            return "list_companies"
        if re.search(r"tips?|prepare|preparation|crack|interview|questions|how to (clear|face)|advice", text) or topics:
            return "interview_tips"
        if re.search(r"skills?|roadmap|become|learn|career|study|syllabus", text):
            return "role_prep"
        if companies:
            return "company_info"

        intent, score = self._classify_similarity(text)
        if intent and score >= 0.25:
            return intent
        if role:
            return "role_prep"
        return "fallback"

    # ------------------------------------------------------------------
    # Formatting helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _reply(text, suggestions=None, intent=""):
        return {"text": text, "suggestions": suggestions or [], "intent": intent}

    @staticmethod
    def _parse_date(s):
        return dt.datetime.strptime(s, "%Y-%m-%d").date()

    def _fmt_date(self, d: dt.date) -> str:
        return d.strftime("%d %b %Y (%a)")

    def _relative(self, d: dt.date) -> str:
        delta = (d - self.today).days
        if delta == 0:
            return "today"
        if delta == 1:
            return "tomorrow"
        if delta < 0:
            return f"{-delta}d ago"
        return f"in {delta} days"

    def _dated_drives(self, company=None):
        """Drives with a real, currently-published fixed date (e.g. TCS NQT cycle)."""
        rows = []
        for d in self.kb.get("drives", []):
            if d.get("rolling"):
                continue
            date = self._parse_date(d["date"])
            if date < self.today:
                continue
            if company and d["company"] != company:
                continue
            rows.append((date, d))
        rows.sort(key=lambda x: x[0])
        return rows

    def _rolling_drives(self, company=None):
        """Companies that hire off-campus on a rolling/batch basis with no fixed public date."""
        rows = [d for d in self.kb.get("drives", []) if d.get("rolling")]
        if company:
            rows = [d for d in rows if d["company"] == company]
        return rows

    # Kept for any external callers; dated drives are the ones with real fixed dates.
    def _upcoming_drives(self, company=None):
        return self._dated_drives(company)

    def _companies_for_role(self, role):
        return [c for c in self.kb["companies"] if role in c.get("roles", [])]

    def _resolve_role(self, role, state):
        return role or state.get("last_role") or state.get("resume_role")

    # ------------------------------------------------------------------
    # Eligibility evaluation
    # ------------------------------------------------------------------
    def evaluate_eligibility(self, company: dict, profile: dict) -> dict:
        """Compare a student profile against a company's criteria."""
        e = company["eligibility"]
        checks = []  # (label, status True/False/None, detail)

        if e.get("min_cgpa", 0) > 0:
            need = e["min_cgpa"]
            if "cgpa" in profile:
                checks.append(("CGPA", profile["cgpa"] >= need, f"needs {need}, you have {profile['cgpa']}"))
            else:
                checks.append(("CGPA", None, f"needs {need} (your CGPA not provided)"))
        else:
            checks.append(("CGPA", True, "no minimum cutoff"))

        if e.get("min_percentage", 0) > 0:
            need = e["min_percentage"]
            if "percentage" in profile:
                checks.append(("Percentage", profile["percentage"] >= need, f"needs {need}%, you have {profile['percentage']}%"))
            elif "cgpa" in profile:
                # Rough conversion (CGPA x 9.5) only as a hint, clearly marked as approximate
                approx = round(profile["cgpa"] * 9.5, 1)
                checks.append(("Percentage", approx >= need, f"needs {need}% (approx. {approx}% from your CGPA)"))
            else:
                checks.append(("Percentage", None, f"needs {need}% (not provided)"))

        max_b = e.get("max_backlogs", 99)
        if max_b >= 99:
            checks.append(("Backlogs", True, "no restriction"))
        elif "backlogs" in profile:
            checks.append(("Backlogs", profile["backlogs"] <= max_b, f"max {max_b} allowed, you have {profile['backlogs']}"))
        else:
            checks.append(("Backlogs", None, f"max {max_b} allowed (your backlogs not provided)"))

        branches = e.get("branches", "All")
        if isinstance(branches, str):
            is_all_branches = branches.strip().lower().startswith("all")
            branches = None if is_all_branches else [b.strip() for b in branches.split(",") if b.strip()]
        else:
            is_all_branches = False

        if is_all_branches:
            checks.append(("Branch", True, "all branches"))
        elif "branch" in profile:
            checks.append(("Branch", profile["branch"] in branches, f"open to {', '.join(branches)}; you are {profile['branch']}"))
        else:
            checks.append(("Branch", None, f"open to {', '.join(branches)} (your branch not provided)"))

        if any(c[1] is False for c in checks):
            verdict = "not_eligible"
        elif any(c[1] is None for c in checks):
            verdict = "unknown"
        else:
            verdict = "eligible"
        return {"verdict": verdict, "checks": checks}

    @staticmethod
    def _icon(status):
        return {True: "met", False: "not met", None: "unknown"}[status]

    # ------------------------------------------------------------------
    # Handlers
    # ------------------------------------------------------------------
    def _h_greeting(self, text, state, companies, role, topics):
        extra = ""
        if state.get("resume_role"):
            extra = f"\n\nI can see your resume was classified as **{state['resume_role']}**, so I can tailor advice to that role."
        return self._reply(
            "Hi, I'm your **Placement & Career Guidance Assistant**. I can help with placement schedules, "
            "company details, eligibility criteria and interview preparation." + extra,
            ["Upcoming placement drives", "Am I eligible for TCS?", "Interview preparation tips", "Which companies suit my resume?"],
        )

    def _h_thanks(self, text, state, companies, role, topics):
        return self._reply("You're welcome! Ask me anything else about placements. Good luck with your preparation!",
                           ["Upcoming placement drives", "Interview preparation tips"])

    def _h_help(self, text, state, companies, role, topics):
        return self._reply(
            "Here is what I can do:\n\n"
            "- **Schedule:** *\"Upcoming drives\"*, *\"When is the Amazon drive?\"*\n"
            "- **Company details:** *\"Tell me about Infosys\"*, *\"TCS package\"*, *\"Wipro selection process\"*\n"
            "- **Eligibility:** *\"Am I eligible for Amazon? I have 7.5 CGPA and no backlogs\"*\n"
            "- **Interview prep:** *\"Aptitude tips\"*, *\"HR questions\"*, *\"How to prepare for Zoho\"*\n"
            "- **Live openings:** *\"Current openings for Staff Nurse\"*, *\"Latest jobs for Electrical Engineer\"*\n"
            "- **Career guidance:** *\"Skills for Data Analyst\"*, *\"Which companies suit my resume?\"*\n\n"
            "Tip: tell me your **CGPA, backlogs and branch** once and I'll remember them for eligibility checks.",
            ["Upcoming placement drives", "List all companies", "Interview preparation tips"],
        )

    def _h_schedule(self, text, state, companies, role, topics):
        company = companies[0] if companies else None
        role_filter = role if (role and not company) else None
        rows = self._dated_drives(company)
        rolling = self._rolling_drives(company)
        if role_filter:
            hiring = {c["name"] for c in self._companies_for_role(role_filter)}
            rows = [(d, r) for d, r in rows if r["company"] in hiring]
            rolling = [r for r in rolling if r["company"] in hiring]

        prefix = ""
        all_rows = rows
        if re.search(r"this week|next 7 days|coming week", text):
            rows = [r for r in rows if (r[0] - self.today).days <= 7]
            scope, window = "this week", True
        elif re.search(r"this month", text):
            rows = [r for r in rows if r[0].month == self.today.month and r[0].year == self.today.year]
            scope, window = "this month", True
        else:
            if company:
                scope = f"for {company}"
            elif role_filter:
                scope = f"for {role_filter}s"
            else:
                scope = "upcoming"
            window = False

        if window and not rows and all_rows:
            prefix = f"No drives are scheduled {scope}. Here are the next ones:\n\n"
            rows, scope = all_rows, "upcoming"

        if not rows and not rolling:
            msg = f"I couldn't find any {scope} placement drives in the schedule."
            if company:
                msg += f" Check with your placement cell, or the official **{company}** careers page, for the latest dates."
            elif role_filter:
                msg += f" No companies in the current data have an upcoming drive hiring for **{role_filter}**."
            return self._reply(msg, ["Upcoming placement drives", "List all companies"])

        blocks = [prefix + f"**Placement drives ({scope})**"]

        if rows:
            lines = ["| Date | Company | Roles | Mode | Register by | Venue |", "|---|---|---|---|---|---|"]
            for date, d in rows[:MAX_TABLE_ROWS]:
                reg = self._parse_date(d["registration_deadline"])
                if reg < self.today:
                    reg_txt = f"{self._fmt_date(reg)}  closed"
                else:
                    reg_txt = f"{self._fmt_date(reg)} ({self._relative(reg)})"
                lines.append(f"| **{self._fmt_date(date)}** ({self._relative(date)}) | [{d['company']}]({self._company_link(d['company'])}) | {d['roles']} | {d['mode']} | {reg_txt} | {d['venue']} |")
            blocks.append("\n".join(lines))
        else:
            blocks.append("*No drive with a fixed public date matches this filter right now — see the rolling hiring below.*")

        if rolling:
            rlines = ["| Company | Roles | Mode | Apply |", "|---|---|---|---|"]
            for d in rolling[:MAX_TABLE_ROWS]:
                verified = "verified" if d.get("verified") else "unverified"
                rlines.append(f"| [{d['company']}]({self._company_link(d['company'])}) | {d['roles']} | {d['mode']} | {verified} — {d['note']} |")
            blocks.append("**Always-open / rolling hiring (no fixed date — apply anytime via the official portal)**\n\n" + "\n".join(rlines))

        note = "\n\n*" + (self._drives_age_note() or "Dates are hand-checked.") + " Off-campus hiring changes fast; for what is open today ask *\"Current openings for <role>\"* and confirm on the official page before applying.*"
        first = rows[0][1]["company"] if rows else (rolling[0]["company"] if rolling else None)
        suggestions = ["Upcoming placement drives"]
        if first:
            suggestions = [f"Tell me about {first}", f"Am I eligible for {first}?", f"How to prepare for {first}"]
        return self._reply("\n\n".join(blocks) + note, suggestions)

    def _h_company_info(self, text, state, companies, role, topics):
        name = companies[0] if companies else state.get("last_company")
        if not name:
            return self._h_list_companies(text, state, companies, role, topics)
        c = self.companies[name]
        e = c["eligibility"]

        focus_pkg = bool(re.search(r"package|ctc|salary|lpa|pay", text))
        focus_rounds = bool(re.search(r"round|process|selection|pattern|stages", text))

        parts = [f"### [{c['name']}]({self._company_link(c['name'])})  ·  *{c['type']}*"]
        if not (focus_pkg or focus_rounds):
            parts.append(c["about"])
            parts.append(f"- **HQ:** {c['hq']}\n- **Job locations:** {', '.join(c['locations'])}")
            parts.append(f"- **Roles matching our taxonomy:** {', '.join(c['roles'])}")
        if focus_pkg or not focus_rounds:
            parts.append(f"- **Package (LPA):** {c['ctc_lpa']}")
        if focus_rounds or not focus_pkg:
            rounds = "\n".join(f"  {i}. {r}" for i, r in enumerate(c["rounds"], 1))
            parts.append(f"- **Selection process:**\n{rounds}")
        if not (focus_pkg or focus_rounds):
            min_cgpa = f"{e['min_cgpa']} CGPA" if e["min_cgpa"] > 0 else "no CGPA cutoff"
            parts.append(f"- **Eligibility (summary):** {min_cgpa}, max backlogs: {e['max_backlogs'] if e['max_backlogs'] < 99 else 'no limit'}")
            nxt = self._dated_drives(name)
            if nxt:
                date, d = nxt[0]
                parts.append(f"- **Next drive:** {self._fmt_date(date)} ({self._relative(date)}), {d['mode']}")
            else:
                rd = self._rolling_drives(name)
                if rd:
                    parts.append(f"- **Hiring window:** {rd[0]['mode']} — {rd[0]['note']}")
        parts.append(
            f"\n**Useful links:** [Official careers page]({self._company_link(c['name'])}) · "
            f"[Jobs on LinkedIn]({self._linkedin_jobs_link(c['name'])}) · "
            f"[Openings on Naukri]({self._naukri_link(c['name'])}) · "
            f"[Openings on Indeed]({self._indeed_link(c['name'])})"
        )
        parts.append("\n*Package and criteria shown are approximate sample data; verify with the official job notification.*")
        return self._reply("\n".join(parts),
                           [f"Am I eligible for {name}?", f"How to prepare for {name}", f"When is the {name} drive?"])

    def _h_eligibility(self, text, state, companies, role, topics):
        profile = state["profile"]
        targets = companies or ([state["last_company"]] if state.get("last_company") else [])

        # Profile-only message (e.g. "I have 7.5 CGPA") with no company: check everything
        if not targets:
            if profile:
                return self._eligibility_overview(profile)
            rows = ["| Company | Min CGPA | Max backlogs | Branches |", "|---|---|---|---|"]
            for c in self.kb["companies"]:
                e = c["eligibility"]
                rows.append(f"| {c['name']} | {e['min_cgpa'] or '-'} | {e['max_backlogs'] if e['max_backlogs'] < 99 else 'No limit'} | "
                            f"{'All' if e['branches'] == 'All' else ', '.join(e['branches'])} |")
            return self._reply(
                "**Eligibility criteria overview**\n\n" + "\n".join(rows) +
                "\n\nTell me your **CGPA, backlogs and branch** (e.g. *\"I have 7.2 CGPA, no backlogs, CSE\"*) and I'll check which companies you qualify for.",
                ["I have 7.5 CGPA, no backlogs, CSE", "Am I eligible for Amazon?"],
            )

        blocks = []
        for name in targets[:3]:
            c = self.companies[name]
            result = self.evaluate_eligibility(c, profile)
            head = {"eligible": "**You meet the listed criteria**",
                    "not_eligible": "**You currently do not meet all criteria**",
                    "unknown": "**Need a few more details to confirm**"}[result["verdict"]]
            lines = [f"### [{name}]({self._company_link(name)})", head]
            lines += [f"- **{label}** ({self._icon(s)}): {detail}" for label, s, detail in result["checks"]]
            blocks.append("\n".join(lines))

        footer = "\n\n*Final eligibility is decided by the company and your placement cell.*"
        if any(self.evaluate_eligibility(self.companies[n], profile)["verdict"] == "unknown" for n in targets[:3]):
            footer = "\n\nShare your missing details, e.g. *\"7.2 CGPA, 0 backlogs, CSE\"*, for a precise answer." + footer
        return self._reply("\n\n".join(blocks) + footer,
                           [f"Tell me about {targets[0]}", f"How to prepare for {targets[0]}", "Which companies suit my resume?"])

    def _eligibility_overview(self, profile):
        buckets = {"eligible": [], "unknown": [], "not_eligible": []}
        for c in self.kb["companies"]:
            buckets[self.evaluate_eligibility(c, profile)["verdict"]].append(c["name"])
        shown = ", ".join(f"{k}: {v}" for k, v in profile.items())
        out = [f"**Eligibility check** for your profile ({shown})\n"]
        if buckets["eligible"]:
            out.append(f"**Eligible:** {', '.join(buckets['eligible'])}")
        if buckets["unknown"]:
            out.append(f"**Need more details:** {', '.join(buckets['unknown'])}")
        if buckets["not_eligible"]:
            out.append(f"**Not eligible currently:** {', '.join(buckets['not_eligible'])}")
        out.append("\n*Final eligibility is decided by the company and your placement cell.*")
        first = (buckets["eligible"] or buckets["unknown"] or [None])[0]
        sugg = [f"Tell me about {first}"] if first else []
        return self._reply("\n".join(out), sugg + ["Which companies suit my resume?"])

    def _h_interview_tips(self, text, state, companies, role, topics):
        parts = []
        if companies:
            c = self.companies[companies[0]]
            parts.append(f"### Preparing for {c['name']}")
            parts.append("**Selection rounds:**\n" + "\n".join(f"{i}. {r}" for i, r in enumerate(c["rounds"], 1)))
            parts.append("**Skills to focus on:** " + ", ".join(c["skills"]))
            parts.append("**Company-specific tips:**\n" + "\n".join(f"- {t}" for t in c["tips"]))

        for t in topics:
            tips = self.kb["general_tips"].get(t)
            if tips:
                parts.append(f"### {TOPIC_TITLES[t]}\n" + "\n".join(f"- {x}" for x in tips))

        r = role or (state.get("last_role") if not companies and not topics else None)
        if r and r in self.kb["role_guidance"]:
            g = self.kb["role_guidance"][r]
            parts.append(f"### {r}: likely questions\n" + "\n".join(f"- {q}" for q in g["questions"]))

        if not parts:
            g = self.kb["general_tips"]
            parts.append("### Interview preparation roadmap")
            parts.append("**1. Aptitude:** " + g["aptitude"][0])
            parts.append("**2. Coding:** " + g["coding"][0])
            parts.append("**3. Technical:** " + g["technical"][0])
            parts.append("**4. HR:** " + g["hr"][0])
            parts.append("**5. Day before:** " + g["day_before"][0])
            parts.append("Ask for a specific area (e.g. *\"HR interview tips\"*) or a company (e.g. *\"How to prepare for Amazon\"*) for detail.")
            if state.get("resume_role"):
                parts.append(f"Since your resume matches **{state['resume_role']}**, try *\"Interview questions for {state['resume_role']}\"*.")

        sugg = []
        if companies:
            sugg.append(f"Am I eligible for {companies[0]}?")
        used = set(topics)
        for t in ["aptitude", "coding", "hr", "group discussion"]:
            if t not in used and len(sugg) < 3:
                sugg.append({"aptitude": "Aptitude tips", "coding": "Coding round tips",
                             "hr": "HR interview tips", "group discussion": "Group discussion tips"}[t])
        return self._reply("\n\n".join(parts), sugg)

    def _h_role_prep(self, text, state, companies, role, topics):
        r = self._resolve_role(role, state)
        if not r:
            return self._reply(
                "Which role are you targeting? I have guidance for: " + ", ".join(self.kb["role_guidance"].keys()) + ".\n\n"
                "Tip: analyse your resume in the **Single Resume Intelligence** tab and I'll use the predicted role automatically.",
                ["Skills for Data Analyst", "Skills for Web Developer", "Skills for DevOps Engineer"])
        g = self.kb["role_guidance"].get(r)
        if not g:
            return self._h_fallback(text, state, companies, role, topics)
        hiring = [c["name"] for c in self._companies_for_role(r)]
        out = [
            f"### Career guidance: {r}",
            "**Core focus areas**\n" + "\n".join(f"- {x}" for x in g["focus"]),
            "**How to prepare**\n" + "\n".join(f"- {x}" for x in g["prep"]),
            "**Common interview questions**\n" + "\n".join(f"- {x}" for x in g["questions"]),
        ]
        if hiring:
            out.append("**Companies hiring for this role:** " + ", ".join(f"[{n}]({self._company_link(n)})" for n in hiring))
        skills_block = self._skills_and_resources_block(r, state)
        if skills_block:
            out.append(skills_block)
        return self._reply("\n\n".join(out), [f"Which companies hire {r}s?", "Upcoming placement drives", "Interview preparation tips"])

    def _h_list_companies(self, text, state, companies, role, topics):
        r = role or (state.get("last_role") if re.search(r"\bthis role\b|\bmy role\b", text) else None)
        cs = self._companies_for_role(r) if r else self.kb["companies"]
        title = f"**Companies hiring {r}s**" if r else "**Companies in the placement pool**"
        lines = ["| Company | Type | Package (LPA) | Locations |", "|---|---|---|---|"]
        for c in cs:
            lines.append(f"| [**{c['name']}**]({self._company_link(c['name'])}) | {c['type']} | {c['ctc_lpa']} | {', '.join(c['locations'][:3])} |")
        if not cs:
            return self._reply(f"No companies in the current data hire for **{r}**.", ["List all companies"])
        return self._reply(title + "\n\n" + "\n".join(lines), [f"Tell me about {cs[0]['name']}", "Upcoming placement drives"])

    def _h_recommend(self, text, state, companies, role, topics):
        r = role or state.get("resume_role") or state.get("last_role")
        if not r:
            return self._reply(
                "I need your target role to recommend companies. Either **analyse your resume** in the *Single Resume Intelligence* "
                "tab (I'll pick up the predicted role), or tell me a role, e.g. *\"Recommend companies for Data Analyst\"*.",
                ["Recommend companies for Data Analyst", "Recommend companies for Java Developer"])
        cs = self._companies_for_role(r)
        source = "your resume" if (not role and state.get("resume_role") == r) else "the role you mentioned"
        if not cs:
            return self._reply(f"No companies in the current data hire for **{r}**.", ["List all companies"])

        profile = state["profile"]
        lines = ["| Company | Package (LPA) | Next drive | Eligibility |", "|---|---|---|---|"]
        for c in cs:
            nxt = self._dated_drives(c["name"])
            if nxt:
                drive = self._fmt_date(nxt[0][0])
            else:
                drive = " Rolling" if self._rolling_drives(c["name"]) else "TBA"
            verdict = self.evaluate_eligibility(c, profile)["verdict"] if profile else "unknown"
            status = {"eligible": " Eligible", "not_eligible": " Not eligible", "unknown": " Share CGPA/backlogs"}[verdict]
            lines.append(f"| [**{c['name']}**]({self._company_link(c['name'])}) | {c['ctc_lpa']} | {drive} | {status} |")
        intro = f"**Companies matching {r}** (based on {source})\n\n"
        body = intro + "\n".join(lines)
        skills_block = self._skills_and_resources_block(r, state)
        if skills_block:
            body += "\n\n" + skills_block
        else:
            body += "\n\nWant to close the skill gap first? Ask *\"Skills for " + r + "\"*."
        return self._reply(body,
                           [f"Tell me about {cs[0]['name']}", f"Interview questions for {r}", "I have 7.5 CGPA, no backlogs, CSE"])

    def _drives_age_note(self) -> str:
        checked = self.kb.get("drives_last_checked")
        if not checked:
            return ""
        age = (self.today - self._parse_date(checked)).days
        note = f"Drive entries were last checked by hand on {self._fmt_date(self._parse_date(checked))} ({age} days ago)."
        if age > 14:
            note += " That is old for off-campus hiring, so treat every date here as unconfirmed and ask for current openings."
        return note

    def _h_live_jobs(self, text, state, companies, role, topics):
        target = self._resolve_role(role, state)
        if not target and companies:
            target = companies[0]
        if not target:
            return self._reply(
                "Which role should I search for? For example *\"Current openings for Staff Nurse\"* or "
                "*\"Latest jobs for Electrical Engineer\"*. If you analyse a resume first, I will use the predicted role.",
                ["Current openings for Staff Nurse", "Latest jobs for Data Analyst"])
        state["last_role"] = target if target in ROLE_ALIASES else state.get("last_role")
        result = self.live_search(target)
        links = live_jobs.board_links(target)
        link_line = " | ".join(f"[{name}]({url})" for name, url in links.items())

        if result.jobs:
            lines = ["| Title | Company | Location | Posted | Source |", "|---|---|---|---|---|"]
            for j in result.jobs[:MAX_TABLE_ROWS]:
                title = f"[{j.title}]({j.url})" if j.url else j.title
                lines.append(f"| {title} | {j.company} | {j.location} | {j.posted or '-'} | {j.source} |")
            stamp = result.fetched_at.strftime("%d %b %Y, %H:%M")
            cached = " (cached for up to 15 minutes)" if result.from_cache else ""
            body = (f"**Live openings for {target}** fetched {stamp}{cached}\n\n" + "\n".join(lines) +
                    f"\n\nSearch the job boards directly: {link_line}")
            return self._reply(body, [f"Skills for {target}", "Upcoming placement drives"])

        why = "; ".join(result.errors) if result.errors else (f"no matching listings; {result.irrelevant_dropped} unrelated results were discarded" if getattr(result, "irrelevant_dropped", 0) else "no listings were returned")
        setup = ""
        if not result.any_key_configured:
            setup = (" Indian listings for every field need a free Adzuna key (ADZUNA_APP_ID and ADZUNA_APP_KEY) "
                     "or a Jooble key (JOOBLE_API_KEY). Paste them in the Live openings tab or set them as "
                     "environment variables.")
        return self._reply(
            f"I could not load live openings for **{target}** ({why}).{setup}\n\n"
            f"These searches run live on each site: {link_line}",
            [f"Skills for {target}", "Upcoming placement drives"])

    def _h_fallback(self, text, state, companies, role, topics):
        return self._reply(
            "I'm not sure I understood that. I can help with **placement schedules, company details, eligibility criteria and interview tips**. "
            "Try one of these:",
            ["Upcoming placement drives", "Tell me about Infosys", "Am I eligible for Amazon?", "Interview preparation tips"])
