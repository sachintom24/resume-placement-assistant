"""
live_jobs.py
Fetches current job openings at request time and keeps only the ones that match the role.

Sources (all streams, not just IT)
----------------------------------
Adzuna India   Real Indian listings for every field. Free key: https://developer.adzuna.com
               Set ADZUNA_APP_ID and ADZUNA_APP_KEY (environment, .streamlit/secrets.toml,
               or paste them in the Live openings tab).
Jooble         Aggregates many Indian boards. Free key: https://jooble.org/api/about
               Set JOOBLE_API_KEY (same three places).
Remotive       No key, but remote tech/marketing jobs only. Used as a last resort and ONLY
               for roles it can actually cover; its results are filtered like all others.

Naukri, LinkedIn and Indeed have no free public API and forbid scraping, so they are offered
as search links (board_links) that open each site's own live search for the role.

Every result passes is_relevant(): the posting title (and, for sources that give one, the
description snippet) must contain a keyword for the role. This is what stops a Pharmacist
search from returning software jobs.

Nothing here raises. Problems are returned in LiveResult.errors.
"""

import os
import re
import time
import datetime as dt
from dataclasses import dataclass, field
from urllib.parse import quote

try:
    import requests
except ImportError:
    requests = None

CACHE_TTL_SECONDS = 15 * 60
REQUEST_TIMEOUT = 10

ROLE_SEARCH_TERMS = {
    "Staff Nurse": "staff nurse", "Pharmacist": "pharmacist",
    "Electrical Engineer": "electrical engineer", "Electronics Engineer": "electronics engineer",
    "Mechanical Engineer": "mechanical engineer", "Civil Engineer": "civil engineer",
    "Data Scientist": "data scientist", "Data Analyst": "data analyst",
    "Web Developer": "web developer", "Machine Learning Engineer": "machine learning engineer",
    "Android Developer": "android developer", "DevOps Engineer": "devops engineer",
    "Java Developer": "java developer", "Business Analyst": "business analyst",
    "Network Engineer": "network engineer", "HR Recruiter": "recruiter",
    "Marketing Manager": "marketing manager", "Financial Analyst": "financial analyst",
    "Sales Executive": "sales executive", "Content Writer": "content writer",
}

# Regex fragments; a posting is relevant if ANY matches its title (or snippet).
ROLE_MATCH = {
    "Staff Nurse": [r"\bnurs(e|es|ing)\b", r"\bgnm\b", r"\banm\b"],
    "Pharmacist": [r"pharmacist", r"pharmacy", r"pharmacovigilance", r"\bpharma\b", r"drug safety"],
    "Electrical Engineer": [r"electrical", r"power systems?", r"substation", r"\bhvac\b.*electrical"],
    "Electronics Engineer": [r"electronics?", r"embedded", r"\bvlsi\b", r"firmware", r"hardware engineer", r"\bpcb\b", r"\bfpga\b"],
    "Mechanical Engineer": [r"mechanical", r"\bcad\b", r"manufacturing engineer", r"design engineer"],
    "Civil Engineer": [r"\bcivil\b", r"site engineer", r"structural", r"quantity surveyor"],
    "Data Scientist": [r"data scien", r"machine learning scientist"],
    "Data Analyst": [r"data analy", r"\bbi analyst", r"business intelligence", r"analytics"],
    "Web Developer": [r"web develop", r"front.?end", r"full.?stack", r"\breact\b", r"\bnode(\.js)?\b", r"web engineer"],
    "Machine Learning Engineer": [r"machine learning", r"\bml engineer", r"\bai engineer", r"deep learning", r"\bmlops\b"],
    "Android Developer": [r"android", r"kotlin", r"mobile (app )?develop"],
    "DevOps Engineer": [r"devops", r"site reliability", r"\bsre\b", r"cloud engineer", r"platform engineer"],
    "Java Developer": [r"\bjava\b", r"spring boot", r"\bj2ee\b"],
    "Business Analyst": [r"business analyst", r"product analyst", r"systems analyst"],
    "Network Engineer": [r"network (engineer|administrator|security)", r"\bnoc\b", r"\bccna\b"],
    "HR Recruiter": [r"recruit", r"talent acquisition", r"\bhr\b", r"human resources"],
    "Marketing Manager": [r"marketing", r"brand manager", r"\bseo\b"],
    "Financial Analyst": [r"financial analy", r"\bfinance\b", r"accountant", r"fp&a", r"investment analy"],
    "Sales Executive": [r"\bsales\b", r"business development", r"account executive"],
    "Content Writer": [r"content", r"copywrit", r"technical writer", r"\beditor\b"],
}

# Roles Remotive can plausibly cover (it is a remote tech/marketing board).
REMOTIVE_ROLES = {
    "Data Scientist", "Data Analyst", "Web Developer", "Machine Learning Engineer", "Android Developer",
    "DevOps Engineer", "Java Developer", "Business Analyst", "Marketing Manager", "Sales Executive",
    "Content Writer", "HR Recruiter", "Financial Analyst",
}


# Adzuna keeps a separate job index per country. (code: (name, currency, indeed domain))
COUNTRIES = {
    "in": ("India", "INR", "in.indeed.com"), "gb": ("United Kingdom", "GBP", "uk.indeed.com"),
    "us": ("United States", "USD", "www.indeed.com"), "au": ("Australia", "AUD", "au.indeed.com"),
    "ca": ("Canada", "CAD", "ca.indeed.com"), "nz": ("New Zealand", "NZD", "nz.indeed.com"),
    "sg": ("Singapore", "SGD", "sg.indeed.com"), "za": ("South Africa", "ZAR", "za.indeed.com"),
    "de": ("Germany", "EUR", "de.indeed.com"), "fr": ("France", "EUR", "fr.indeed.com"),
    "nl": ("Netherlands", "EUR", "nl.indeed.com"), "it": ("Italy", "EUR", "it.indeed.com"),
    "es": ("Spain", "EUR", "es.indeed.com"), "at": ("Austria", "EUR", "at.indeed.com"),
    "be": ("Belgium", "EUR", "be.indeed.com"), "ch": ("Switzerland", "CHF", "ch.indeed.com"),
    "pl": ("Poland", "PLN", "pl.indeed.com"), "br": ("Brazil", "BRL", "br.indeed.com"),
    "mx": ("Mexico", "MXN", "mx.indeed.com"),
}
# Job titles in these countries are mostly in English, so the English title filter is safe there.
ENGLISH_TITLE_COUNTRIES = {"in", "gb", "us", "au", "ca", "nz", "sg", "za"}


@dataclass
class JobPosting:
    title: str
    company: str
    location: str
    url: str
    posted: str
    source: str
    salary: str = ""


@dataclass
class LiveResult:
    query: str
    jobs: list = field(default_factory=list)
    fetched_at: dt.datetime = field(default_factory=dt.datetime.now)
    sources_used: list = field(default_factory=list)
    errors: list = field(default_factory=list)
    adzuna_configured: bool = False
    jooble_configured: bool = False
    irrelevant_dropped: int = 0
    from_cache: bool = False

    @property
    def any_key_configured(self) -> bool:
        return self.adzuna_configured or self.jooble_configured


_CACHE = {}
_RUNTIME = {"adzuna_id": "", "adzuna_key": "", "jooble_key": ""}


def set_credentials(adzuna_id="", adzuna_key="", jooble_key=""):
    """Credentials entered in the UI. Empty strings fall back to environment variables."""
    _RUNTIME.update(adzuna_id=(adzuna_id or "").strip(), adzuna_key=(adzuna_key or "").strip(),
                    jooble_key=(jooble_key or "").strip())


def _secrets_file_values() -> dict:
    """Read KEY = "value" lines from .streamlit/secrets.toml next to this file or in the working
    directory. Streamlit only looks in the folder you launched from, so this makes the keys load
    wherever the app is started."""
    here = os.path.dirname(os.path.abspath(__file__))
    paths = [os.path.join(here, ".streamlit", "secrets.toml"), os.path.join(here, "secrets.toml"),
             os.path.join(os.getcwd(), ".streamlit", "secrets.toml")]
    values = {}
    for p in paths:
        try:
            with open(p, "r", encoding="utf-8-sig") as f:
                for line in f:
                    m = re.match(r'\s*([A-Z_]+)\s*=\s*["\']([^"\']*)["\']', line)
                    if m:
                        values.setdefault(m.group(1), (m.group(2).strip(), p))
        except OSError:
            continue
    return values


def adzuna_credentials_with_source(creds=None):
    """Returns ((app_id, app_key), source) or (None, None). Order: passed in, set_credentials, env, secrets file."""
    if creds and creds[0] and creds[1]:
        return (creds[0].strip(), creds[1].strip()), "the sidebar"
    if _RUNTIME["adzuna_id"] and _RUNTIME["adzuna_key"]:
        return (_RUNTIME["adzuna_id"], _RUNTIME["adzuna_key"]), "set_credentials"
    i, k = os.environ.get("ADZUNA_APP_ID", "").strip(), os.environ.get("ADZUNA_APP_KEY", "").strip()
    if i and k:
        return (i, k), "environment variables"
    vals = _secrets_file_values()
    if "ADZUNA_APP_ID" in vals and "ADZUNA_APP_KEY" in vals and vals["ADZUNA_APP_ID"][0] and vals["ADZUNA_APP_KEY"][0]:
        return (vals["ADZUNA_APP_ID"][0], vals["ADZUNA_APP_KEY"][0]), vals["ADZUNA_APP_ID"][1]
    return None, None


def adzuna_credentials(creds=None):
    return adzuna_credentials_with_source(creds)[0]


def jooble_credentials():
    k = _RUNTIME["jooble_key"] or os.environ.get("JOOBLE_API_KEY", "").strip()
    if not k:
        k = _secrets_file_values().get("JOOBLE_API_KEY", ("", ""))[0]
    return k or None


def check_adzuna(creds=None, country="in"):
    """Makes one tiny request and says exactly what happened. Returns (ok, message)."""
    c = adzuna_credentials(creds)
    if not c:
        return False, "No Adzuna keys found."
    if requests is None:
        return False, "The requests package is not installed (pip install requests)."
    try:
        r = requests.get(f"https://api.adzuna.com/v1/api/jobs/{country}/search/1",
                         params={"app_id": c[0], "app_key": c[1], "results_per_page": 1, "what": "engineer",
                                 "content-type": "application/json"}, timeout=REQUEST_TIMEOUT)
        code = getattr(r, "status_code", 200)
        if code in (401, 403):
            return False, f"Adzuna rejected the keys (HTTP {code}). Re-copy the App ID and App key from developer.adzuna.com."
        if code == 429:
            return False, "Adzuna says the call limit is used up (HTTP 429). Try again later."
        r.raise_for_status()
        total = r.json().get("count", 0)
        return True, f"Connected. Adzuna {COUNTRIES.get(country, (country,))[0]} reports {total:,} engineer openings in total."
    except Exception as exc:
        return False, f"Could not reach Adzuna: {exc}"


def search_term_for(role_or_query: str) -> str:
    return ROLE_SEARCH_TERMS.get(role_or_query, role_or_query).strip()


def is_relevant(job: JobPosting, role_or_query: str, snippet: str = "") -> bool:
    """True if the title (or snippet) contains a keyword for the role."""
    title = (job.title or "").lower()
    hay = f"{title} {(snippet or '').lower()}"
    patterns = ROLE_MATCH.get(role_or_query)
    if patterns:
        return any(re.search(p, title) or (snippet and re.search(p, hay)) for p in patterns)
    words = [w for w in re.findall(r"[a-z]{3,}", role_or_query.lower())]
    return bool(words) and any(w in hay for w in words)


_TERM_TO_ROLE = {t.lower(): r for r, t in ROLE_SEARCH_TERMS.items()}
_TERM_TO_ROLE.update({r.lower(): r for r in ROLE_SEARCH_TERMS})


def filter_relevant(jobs, role_or_query: str) -> list:
    """Keep postings whose title matches the role. Accepts 'Pharmacist' or 'pharmacist'. Order is preserved."""
    role = _TERM_TO_ROLE.get((role_or_query or "").strip().lower(), role_or_query)
    return [j for j in jobs if is_relevant(j, role)]


def board_links(role_or_query: str, location: str = "India", country: str = "in") -> dict:
    """Live search pages on the big boards. They run the search themselves, so they are always current."""
    term = search_term_for(role_or_query)
    cname = COUNTRIES[country][0] if country in COUNTRIES else ""
    place = location if location and location.lower() != cname.lower() else cname
    q, loc = quote(term), quote(place)
    indeed = COUNTRIES.get(country, ("", "", "www.indeed.com"))[2]
    links = {}
    if country == "in":
        slug = term.replace(" ", "-")
        links["Naukri"] = f"https://www.naukri.com/{slug}-jobs" + ("" if place.lower() == "india" else f"-in-{quote(place.lower().replace(' ', '-'))}")
    links["LinkedIn"] = f"https://www.linkedin.com/jobs/search/?keywords={q}" + (f"&location={loc}" if place else "") + "&f_TPR=r604800"
    links["Indeed"] = f"https://{indeed}/jobs?q={q}&l={quote(location if location and location.lower() != cname.lower() else '')}&fromage=7"
    links["Google Jobs"] = f"https://www.google.com/search?q={q}+jobs" + (f"+in+{loc}" if place else "") + "&ibp=htl;jobs"
    return links


# ----------------------------------------------------------------------------
# Sources. Each returns a list of (JobPosting, snippet).
# ----------------------------------------------------------------------------
def parse_adzuna(payload: dict) -> list:
    return [j for j, _ in _parse_adzuna(payload)]


def _parse_adzuna(payload: dict, currency: str = "INR") -> list:
    out = []
    for item in payload.get("results", []):
        lo, hi = item.get("salary_min"), item.get("salary_max")
        salary = ""
        if lo and hi:
            salary = f"{currency} {int(lo):,} - {int(hi):,} per year"
            if str(item.get("salary_is_predicted", "0")) == "1":
                salary += " (estimated)"
        out.append((JobPosting(
            title=re.sub(r"</?strong>", "", item.get("title") or "").strip(),
            company=(item.get("company") or {}).get("display_name", "Not stated"),
            location=(item.get("location") or {}).get("display_name", ""),
            url=item.get("redirect_url", ""), posted=(item.get("created") or "")[:10],
            source="Adzuna", salary=salary), item.get("description") or ""))
    return out


ROLE_BROAD_TERMS = {
    "Staff Nurse": "nurse nursing", "Pharmacist": "pharmacist pharmacy pharma", "Electrical Engineer": "electrical engineer",
    "Electronics Engineer": "electronics embedded vlsi", "Mechanical Engineer": "mechanical engineer",
    "Civil Engineer": "civil engineer site", "Data Scientist": "data scientist", "Data Analyst": "data analyst analytics",
    "Web Developer": "web developer frontend fullstack", "Machine Learning Engineer": "machine learning ai engineer",
    "Android Developer": "android developer", "DevOps Engineer": "devops cloud engineer", "Java Developer": "java developer",
    "Business Analyst": "business analyst", "Network Engineer": "network engineer", "HR Recruiter": "recruiter hr talent",
    "Marketing Manager": "marketing manager digital", "Financial Analyst": "financial analyst finance",
    "Sales Executive": "sales executive", "Content Writer": "content writer copywriter",
}


def _fetch_adzuna(term, location, creds, broad=None, country="in"):
    """broad: space separated words matched with OR and a longer date window, used when the exact phrase finds nothing."""
    app_id, app_key = creds
    params = {"app_id": app_id, "app_key": app_key, "results_per_page": 50, "what": term,
              "sort_by": "date", "max_days_old": 30, "content-type": "application/json"}
    if broad:
        params.pop("what"); params["what_or"] = broad; params["max_days_old"] = 90
    if location and location.lower() not in ("india", COUNTRIES.get(country, ("",))[0].lower()):
        params["where"] = location
    r = requests.get(f"https://api.adzuna.com/v1/api/jobs/{country}/search/1", params=params, timeout=REQUEST_TIMEOUT)
    if getattr(r, "status_code", 200) in (401, 403):
        raise PermissionError(f"Adzuna rejected the keys (HTTP {r.status_code}). Check the App ID and App key.")
    r.raise_for_status()
    return _parse_adzuna(r.json(), COUNTRIES.get(country, ("", "INR"))[1])


def parse_jooble(payload: dict) -> list:
    return [j for j, _ in _parse_jooble(payload)]


def _parse_jooble(payload: dict) -> list:
    out = []
    for item in payload.get("jobs", []):
        out.append((JobPosting(
            title=re.sub(r"<[^>]+>", "", item.get("title") or "").strip(),
            company=item.get("company") or "Not stated", location=item.get("location") or "",
            url=item.get("link", ""), posted=(item.get("updated") or "")[:10],
            source="Jooble", salary=item.get("salary") or ""), re.sub(r"<[^>]+>", "", item.get("snippet") or "")))
    return out


def _fetch_jooble(term, location, key):
    r = requests.post(f"https://jooble.org/api/{key}", json={"keywords": term, "location": location or "India"},
                      timeout=REQUEST_TIMEOUT)
    if getattr(r, "status_code", 200) in (401, 403, 404):
        raise PermissionError(f"Jooble rejected the key (HTTP {r.status_code}). Check JOOBLE_API_KEY.")
    r.raise_for_status()
    return _parse_jooble(r.json())


def parse_remotive(payload: dict) -> list:
    return [j for j, _ in _parse_remotive(payload)]


def _parse_remotive(payload: dict) -> list:
    return [(JobPosting(
        title=item.get("title", ""), company=item.get("company_name", "Not stated"),
        location=item.get("candidate_required_location") or "Remote", url=item.get("url", ""),
        posted=(item.get("publication_date") or "")[:10], source="Remotive (remote only)",
        salary=item.get("salary", "") or ""), "") for item in payload.get("jobs", [])]


def _fetch_remotive(term):
    r = requests.get("https://remotive.com/api/remote-jobs", params={"search": term, "limit": 50}, timeout=REQUEST_TIMEOUT)
    r.raise_for_status()
    return _parse_remotive(r.json())


# ----------------------------------------------------------------------------
def search_jobs(role_or_query: str, location: str = "India", limit: int = 15, force_refresh: bool = False,
                creds=None, country: str = "in") -> LiveResult:
    role_or_query = _TERM_TO_ROLE.get((role_or_query or "").strip().lower(), role_or_query)
    term = search_term_for(role_or_query)
    creds, jkey = adzuna_credentials(creds), jooble_credentials()
    key = (term.lower(), (location or "").lower(), limit, bool(creds), bool(jkey), country)
    now = time.time()
    if not force_refresh and key in _CACHE and now - _CACHE[key][0] < CACHE_TTL_SECONDS:
        cached = _CACHE[key][1]
        cached.from_cache = True
        return cached

    result = LiveResult(query=term, adzuna_configured=bool(creds), jooble_configured=bool(jkey))
    if requests is None:
        result.errors.append("The 'requests' package is not installed (pip install requests).")
        return result

    raw = []
    if creds:
        try:
            if country in COUNTRIES:
                got = _fetch_adzuna(term, location, creds, country=country)
                if not any(is_relevant(j, role_or_query, sn) for j, sn in got):
                    got += _fetch_adzuna(term, location, creds, broad=ROLE_BROAD_TERMS.get(role_or_query, term), country=country)
            else:
                got = []
                result.errors.append(f"Adzuna has no job index for this country, so only Jooble and the job-board links can be used.")
            raw += got; result.sources_used.append("Adzuna India")
        except Exception as exc:
            result.errors.append(f"Adzuna request failed: {exc}")
    if jkey:
        try:
            raw += _fetch_jooble(term, (location if location and location.lower() != "india" else COUNTRIES.get(country, ("India",))[0]), jkey); result.sources_used.append("Jooble")
        except Exception as exc:
            result.errors.append(f"Jooble request failed: {exc}")
    if not raw and not result.errors and country == "in":
        if role_or_query in REMOTIVE_ROLES:
            try:
                raw += _fetch_remotive(term); result.sources_used.append("Remotive")
            except Exception as exc:
                result.errors.append(f"Remotive request failed: {exc}")
        else:
            result.errors.append(f"No job-search key is set, and the free fallback (Remotive) only covers remote tech and marketing, so {role_or_query} was not searched")

    seen = set()
    for job, snippet in raw:
        if country in ENGLISH_TITLE_COUNTRIES and not is_relevant(job, role_or_query, snippet):
            result.irrelevant_dropped += 1
            continue
        dedupe = (job.title.lower(), job.company.lower(), job.location.lower())
        if dedupe in seen:
            continue
        seen.add(dedupe)
        result.jobs.append(job)
    result.jobs.sort(key=lambda j: j.posted or "", reverse=True)
    result.jobs = result.jobs[:limit]

    result.fetched_at = dt.datetime.now()
    if result.jobs:
        _CACHE[key] = (now, result)
    return result


def clear_cache():
    _CACHE.clear()
