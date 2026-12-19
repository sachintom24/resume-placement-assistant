"""
test_chatbot.py
Sanity tests for the Placement & Career Guidance chatbot (no model files needed).
Run:  python test_chatbot.py
"""

import datetime as dt
from chatbot_engine import PlacementChatbot
import live_jobs

# Tests must never depend on (or use) the developer's real keys file.
_REAL_SECRETS_READER = live_jobs._secrets_file_values
live_jobs._secrets_file_values = lambda: {}

TODAY = dt.date(2026, 9, 20)


def _fake_live_search(query):
    """Offline stand-in for live_jobs.search_jobs so tests never touch the network."""
    res = live_jobs.LiveResult(query=query)
    res.jobs = [live_jobs.JobPosting("Staff Nurse - ICU", "City Hospital", "Bengaluru", "https://example.org/j/1", "2026-09-28", "Adzuna")]
    res.adzuna_configured = True
    return res


def new_bot(resume_role=None):
    bot = PlacementChatbot(today=TODAY, live_search=_fake_live_search)
    return bot, bot.new_state(resume_role=resume_role)


def test_intents():
    bot, st = new_bot()
    cases = {
        "hi": "greeting",
        "thanks a lot": "thanks",
        "what can you do": "help",
        "upcoming placement drives": "schedule",
        "when is the amazon drive?": "schedule",
        "tell me about infosys": "company_info",
        "wipro package": "company_info",
        "am i eligible for tcs": "eligibility",
        "minimum cgpa for amazon": "eligibility",
        "how to prepare for hr round": "interview_tips",
        "aptitude tips": "interview_tips",
        "which companies hire data analysts": "list_companies",
        "list all companies": "list_companies",
        "which companies suit my resume": "recommend",
        "skills for devops engineer": "role_prep",
        "current openings for staff nurse": "live_jobs",
        "latest jobs for electrical engineer": "live_jobs",
        "blah blah xyz": "fallback",
    }
    for msg, expected in cases.items():
        got = bot.respond(msg, bot.new_state())["intent"]
        assert got == expected, f"'{msg}': expected {expected}, got {got}"
    print("  -> intent detection OK")


def test_schedule():
    bot, st = new_bot()
    r = bot.respond("upcoming drives", st)["text"]
    assert "TCS" in r and "Infosys" in r  # TCS has a fixed date; Infosys is rolling
    r = bot.respond("when is the amazon drive", st)["text"]
    assert "Amazon" in r and "Rolling" not in r.split("TCS")[0]  # Amazon-only filter excludes TCS's row
    assert "rolling" in r.lower() and "TCS" not in r
    print("  -> schedule OK")


def test_past_drives_hidden():
    bot = PlacementChatbot(today=dt.date(2027, 6, 1))
    r = bot.respond("upcoming drives", bot.new_state())["text"]
    # TCS's fixed-date NQT cycle (19 Oct 2026) is in the past by this point, so it must not
    # appear as a dated drive any more...
    assert "19 Oct 2026" not in r
    # ...but companies with genuinely rolling/no-fixed-date hiring should still be listed,
    # since "rolling" means always open, not tied to a calendar date.
    assert "Amazon" in r and "rolling" in r.lower()
    print("  -> past drives hidden, rolling drives still shown OK")


def test_eligibility_and_memory():
    bot, st = new_bot()
    r = bot.respond("am i eligible for amazon? i have 7.5 cgpa, no backlogs, cse", st)["text"]
    assert "meet the listed criteria" in r and st["profile"] == {"cgpa": 7.5, "backlogs": 0, "branch": "CSE"}
    # Follow-up uses remembered company + profile
    st2 = bot.new_state()
    bot.respond("tell me about infosys", st2)
    r = bot.respond("I have 6.5 cgpa and 2 backlogs, am i eligible?", st2)["text"]
    assert "Infosys" in r and "do not meet" in r
    # Missing details -> asks
    r = bot.respond("eligibility for tcs", bot.new_state())["text"]
    assert "more details" in r
    # Zoho has no cutoff
    r = bot.respond("am i eligible for zoho, 5 cgpa and 3 backlogs", bot.new_state())["text"]
    assert "meet the listed criteria" in r
    # Branch restriction
    r = bot.respond("am i eligible for amazon, 8 cgpa, no backlogs, mechanical", bot.new_state())["text"]
    assert "do not meet" in r
    print("  -> eligibility & memory OK")


def test_profile_only_overview():
    bot, st = new_bot()
    r = bot.respond("I have 8.2 cgpa, no backlogs, cse", st)
    assert r["intent"] == "eligibility" and "Eligible" in r["text"]
    print("  -> profile-only overview OK")


def test_extract_profile():
    p = PlacementChatbot.extract_profile
    assert p("cgpa is 8.1")["cgpa"] == 8.1
    assert p("7.9/10 cgpa")["cgpa"] == 7.9
    assert p("i have 2 active backlogs")["backlogs"] == 2
    assert p("no backlogs")["backlogs"] == 0
    assert p("75% in 12th")["percentage"] == 75
    assert p("i study information technology")["branch"] == "IT"
    assert p("my branch is it")["branch"] == "IT"
    assert "branch" not in p("what is it like at amazon")
    assert "branch" not in p("does it pay well")
    print("  -> profile extraction OK")


def test_interview_tips():
    bot, st = new_bot()
    r = bot.respond("how to prepare for amazon", st)["text"]
    assert "Leadership" in r
    r = bot.respond("hr interview tips", bot.new_state())["text"]
    assert "STAR" in r
    r = bot.respond("interview questions for devops engineer", bot.new_state())["text"]
    assert "Kubernetes" in r
    r = bot.respond("interview tips", bot.new_state())["text"]
    assert "roadmap" in r
    print("  -> interview tips OK")


def test_resume_personalisation():
    bot, st = new_bot(resume_role="Data Scientist")
    r = bot.respond("which companies suit my resume", st)["text"]
    assert "Data Scientist" in r and "Amazon" in r
    r = bot.respond("hi", bot.new_state(resume_role="Web Developer"))["text"]
    assert "Web Developer" in r
    r = bot.respond("what skills should i learn", st)["text"]
    assert "Data Scientist" in r
    r = bot.respond("recommend companies", bot.new_state())["text"]
    assert "target role" in r
    print("  -> resume personalisation OK")


def test_all_roles_have_guidance_and_companies():
    bot, _ = new_bot()
    import pandas as pd
    cats = pd.read_csv("job_descriptions.csv")["category"].tolist()
    for cat in cats:
        assert cat in bot.kb["role_guidance"], f"missing guidance for {cat}"
        assert bot._companies_for_role(cat), f"no company hires {cat}"
    print(f"  -> all {len(cats)} categories covered OK")


def test_new_roles_and_employers():
    bot, st = new_bot()
    r = bot.respond("which companies hire staff nurses", st)["text"]
    assert "Apollo Hospitals" in r and "Fortis" in r
    r = bot.respond("which companies hire electrical engineers", bot.new_state())["text"]
    assert "Siemens" in r and "Tata Power" in r
    # a role phrase must not be stored as the student's branch
    st2 = bot.new_state()
    bot.respond("which companies hire electrical engineers", st2)
    assert "branch" not in st2["profile"]
    r = bot.respond("am i eligible for apollo hospitals, 70% and no backlogs, b.sc nursing", bot.new_state())["text"]
    assert "meet the listed criteria" in r
    r = bot.respond("am i eligible for apollo hospitals, 70% and no backlogs, cse", bot.new_state())["text"]
    assert "do not meet" in r
    print("  -> nursing / pharmacy / electrical roles and employers OK")


def test_live_jobs():
    bot, st = new_bot()
    r = bot.respond("current openings for staff nurse", st)
    assert r["intent"] == "live_jobs" and "City Hospital" in r["text"] and "fetched" in r["text"]
    # No role anywhere -> asks which role
    r = bot.respond("latest job openings", bot.new_state())["text"]
    assert "Which role" in r
    # Uses the resume role when none is typed
    r = bot.respond("show current openings", bot.new_state(resume_role="Data Analyst"))["text"]
    assert "Data Analyst" in r
    # Failure path is honest and still gives live search links
    def broken(query):
        res = live_jobs.LiveResult(query=query)
        res.errors.append("timeout")
        return res
    bot2 = PlacementChatbot(today=TODAY, live_search=broken)
    r = bot2.respond("current openings for pharmacist", bot2.new_state())["text"]
    assert "could not load" in r and "naukri.com" in r and "ADZUNA" in r
    print("  -> live jobs OK")


def test_live_parsers():
    adz = {"results": [{"title": "<strong>Staff</strong> Nurse", "company": {"display_name": "X Hospital"},
                        "location": {"display_name": "Pune, Maharashtra"}, "redirect_url": "https://a/b",
                        "created": "2026-09-30T08:00:00Z", "salary_min": 240000, "salary_max": 300000}]}
    j = live_jobs.parse_adzuna(adz)[0]
    assert j.title == "Staff Nurse" and j.company == "X Hospital" and j.posted == "2026-09-30" and "240,000" in j.salary
    rem = {"jobs": [{"title": "Data Analyst", "company_name": "Y", "candidate_required_location": "Worldwide",
                     "url": "https://r/1", "publication_date": "2026-09-29T10:00:00"}]}
    assert live_jobs.parse_remotive(rem)[0].location == "Worldwide"
    links = live_jobs.board_links("Staff Nurse")
    assert {"Naukri", "LinkedIn", "Indeed"} <= set(links) and "staff%20nurse" in links["LinkedIn"]
    print("  -> live parsers OK")


def test_live_results_are_filtered_by_title():
    mk = lambda title: live_jobs.JobPosting(title, "Co", "Remote", "https://x/1", "2026-09-30", "Remotive")
    jobs = [mk("Senior back-end Engineer"), mk("Hospital Pharmacist"), mk("Content Reviewer"), mk("Clinical Pharmacy Associate")]
    kept = live_jobs.filter_relevant(jobs, "pharmacist")
    assert [j.title for j in kept] == ["Hospital Pharmacist", "Clinical Pharmacy Associate"]
    assert live_jobs.filter_relevant(jobs, "staff nurse") == []
    # remote board is not used at all for roles it cannot cover
    orig = live_jobs._fetch_remotive
    live_jobs._fetch_remotive = lambda *a, **k: (_ for _ in ()).throw(AssertionError("Remotive must not be called"))
    try:
        live_jobs.clear_cache()
        res = live_jobs.search_jobs("Pharmacist", force_refresh=True)
        assert res.jobs == [] and any("Remotive" in e for e in res.errors)
    finally:
        live_jobs._fetch_remotive = orig
    print("  -> live results filtered by title OK")


def test_live_search_end_to_end_with_mocked_http():
    """Keys unlock Adzuna, only pharmacy titles survive, wrong keys give a clear message."""
    import os
    for k in ("ADZUNA_APP_ID", "ADZUNA_APP_KEY"):
        os.environ.pop(k, None)

    class Resp:
        def __init__(self, data, code=200):
            self._d, self.status_code = data, code
        def json(self):
            return self._d
        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

    row = lambda title, co: {"title": title, "company": {"display_name": co}, "location": {"display_name": "Chennai"},
                             "redirect_url": "https://x/" + title[:3], "created": "2026-10-01T00:00:00Z"}
    adz = {"results": [row("Clinical Pharmacist", "Apollo"), row("Senior Java Developer", "X"), row("Retail Pharmacy Manager", "MedPlus")]}

    def fake_get(url, params=None, timeout=None):
        if "adzuna" in url:
            return Resp(adz) if params.get("app_id") == "good" else Resp({}, 401)
        raise AssertionError("Remotive must not be called for Pharmacist")

    real = live_jobs.requests
    live_jobs.requests = type("FakeRequests", (), {"get": staticmethod(fake_get)})
    try:
        live_jobs.clear_cache()
        r = live_jobs.search_jobs("Pharmacist", creds=("good", "k"), force_refresh=True)
        assert [j.title for j in r.jobs] == ["Clinical Pharmacist", "Retail Pharmacy Manager"], [j.title for j in r.jobs]
        r = live_jobs.search_jobs("Pharmacist", creds=("bad", "k"), force_refresh=True)
        assert r.jobs == [] and "rejected the keys" in " ".join(r.errors)
        # the chatbot path: keys passed through live_search reach the same code
        bot = PlacementChatbot(today=TODAY, live_search=lambda q: live_jobs.search_jobs(q, creds=("good", "k"), force_refresh=True))
        reply = bot.respond("current openings for pharmacist", bot.new_state())["text"]
        assert "Clinical Pharmacist" in reply and "Java" not in reply
    finally:
        live_jobs.requests = real
        live_jobs.clear_cache()
    print("  -> live search with keys, title filtering and bad-key message OK")


def test_screenshot_case_and_jooble_and_all_roles():
    """The reported bug: Remotive-style IT results must never appear for a Pharmacist search."""
    it_jobs = [live_jobs.JobPosting(x, "Co", "Remote", "u", "2026-09-30", "Remotive") for x in
               ["Senior back-end Engineer", "Content Reviewer - United States", "Frontend Web Application Developer",
                "Senior Shopify Developer", "Senior AI Engineer", "Senior .NET Full-stack Developer"]]
    assert live_jobs.filter_relevant(it_jobs, "Pharmacist") == []
    assert live_jobs.filter_relevant(it_jobs, "Staff Nurse") == []
    assert live_jobs.filter_relevant(it_jobs, "Electrical Engineer") == []
    assert len(live_jobs.filter_relevant(it_jobs, "Web Developer")) == 2
    # every role has a search term and match patterns, and a sample title of its own kind passes
    sample = {"Staff Nurse": "Staff Nurse - ICU", "Pharmacist": "Clinical Pharmacist", "Electrical Engineer": "Electrical Engineer Trainee",
              "Electronics Engineer": "Embedded Firmware Engineer", "Mechanical Engineer": "Mechanical Design Engineer",
              "Civil Engineer": "Civil Site Engineer", "Data Scientist": "Data Scientist", "Data Analyst": "Data Analyst",
              "Web Developer": "Full Stack Developer", "Machine Learning Engineer": "Machine Learning Engineer",
              "Android Developer": "Android Developer", "DevOps Engineer": "DevOps Engineer", "Java Developer": "Java Developer",
              "Business Analyst": "Business Analyst", "Network Engineer": "Network Engineer", "HR Recruiter": "Talent Acquisition Executive",
              "Marketing Manager": "Digital Marketing Manager", "Financial Analyst": "Financial Analyst",
              "Sales Executive": "Sales Executive", "Content Writer": "Content Writer"}
    assert set(sample) == set(live_jobs.ROLE_SEARCH_TERMS) == set(live_jobs.ROLE_MATCH)
    for role, title in sample.items():
        job = live_jobs.JobPosting(title, "Co", "India", "u", "2026-10-01", "x")
        assert live_jobs.filter_relevant([job], role) == [job], role
    assert live_jobs.filter_relevant([live_jobs.JobPosting("JavaScript Developer", "C", "I", "u", "", "x")], "Java Developer") == []

    class Resp:
        status_code = 200
        def __init__(self, d): self._d = d
        def json(self): return self._d
        def raise_for_status(self): pass
    jooble = {"jobs": [{"title": "Staff Nurse", "company": "Hosp", "location": "Pune", "link": "https://j/1", "updated": "2026-10-02T00:00:00",
                        "snippet": "ward duties"}, {"title": "Java Dev", "company": "X", "location": "Pune", "link": "https://j/2"}]}
    real = live_jobs.requests
    live_jobs.requests = type("R", (), {"get": staticmethod(lambda *a, **k: Resp({})), "post": staticmethod(lambda *a, **k: Resp(jooble))})
    live_jobs.set_credentials(jooble_key="jk")
    try:
        live_jobs.clear_cache()
        r = live_jobs.search_jobs("Staff Nurse", force_refresh=True)
        assert [j.title for j in r.jobs] == ["Staff Nurse"] and r.sources_used == ["Jooble"] and r.irrelevant_dropped == 1
    finally:
        live_jobs.requests = real
        live_jobs.set_credentials()
        live_jobs.clear_cache()
    print("  -> unrelated jobs rejected for every role, Jooble source OK")


def test_key_loading_test_button_and_broad_retry():
    import os, tempfile
    # secrets file is read from a given folder regardless of where Streamlit was launched
    d = tempfile.mkdtemp()
    os.makedirs(os.path.join(d, ".streamlit"))
    with open(os.path.join(d, ".streamlit", "secrets.toml"), "w") as f:
        f.write('ADZUNA_APP_ID = "abc123"\nADZUNA_APP_KEY = "k9"\n# JOOBLE_API_KEY = "x"\n')
    cwd, real_file = os.getcwd(), live_jobs.__file__
    os.chdir(d); live_jobs.__file__ = os.path.join(d, "live_jobs.py")
    live_jobs._secrets_file_values = _REAL_SECRETS_READER
    try:
        creds, src = live_jobs.adzuna_credentials_with_source(None)
        assert creds == ("abc123", "k9") and "secrets.toml" in src
        assert live_jobs.jooble_credentials() is None            # commented line is ignored
        assert live_jobs.adzuna_credentials_with_source(("x", "y"))[1] == "the sidebar"
    finally:
        os.chdir(cwd); live_jobs.__file__ = real_file
        live_jobs._secrets_file_values = lambda: {}

    class Resp:
        def __init__(self, d, code=200): self._d, self.status_code = d, code
        def json(self): return self._d
        def raise_for_status(self):
            if self.status_code >= 400: raise RuntimeError(f"HTTP {self.status_code}")
    calls = []
    def fake_get(url, params=None, timeout=None):
        calls.append(dict(params))
        if "what_or" in params:   # the broader second attempt finds the job
            return Resp({"results": [{"title": "Registered Nurse - Ward", "company": {"display_name": "H"}, "location": {"display_name": "Pune"},
                                      "redirect_url": "https://a/1", "created": "2026-10-01T00:00:00Z"}]})
        return Resp({"results": [], "count": 12345})
    real = live_jobs.requests
    live_jobs.requests = type("R", (), {"get": staticmethod(fake_get)})
    try:
        live_jobs.clear_cache()
        r = live_jobs.search_jobs("Staff Nurse", force_refresh=True, creds=("i", "k"))
        assert [j.title for j in r.jobs] == ["Registered Nurse - Ward"] and len(calls) == 2
        ok, msg = live_jobs.check_adzuna(("i", "k"))
        assert ok and "12,345" in msg
        live_jobs.requests = type("R", (), {"get": staticmethod(lambda *a, **k: Resp({}, 401))})
        ok, msg = live_jobs.check_adzuna(("i", "k"))
        assert not ok and "rejected the keys" in msg
        ok, msg = live_jobs.check_adzuna(None)
        assert not ok and "No Adzuna keys" in msg
    finally:
        live_jobs.requests = real
        live_jobs.clear_cache()
    print("  -> secrets file loading, Test connection, broader retry OK")


def test_other_countries():
    class Resp:
        status_code = 200
        def __init__(self, d): self._d = d
        def json(self): return self._d
        def raise_for_status(self): pass
    urls = []
    def fake_get(url, params=None, timeout=None):
        urls.append((url, dict(params)))
        title = "Krankenpfleger (m/w/d)" if "/de/" in url else "Registered Nurse"
        return Resp({"results": [{"title": title, "company": {"display_name": "H"}, "location": {"display_name": "X"},
                                  "redirect_url": "https://a/1", "created": "2026-10-01T00:00:00Z",
                                  "salary_min": 30000, "salary_max": 40000}], "count": 1})
    real = live_jobs.requests
    live_jobs.requests = type("R", (), {"get": staticmethod(fake_get)})
    try:
        live_jobs.clear_cache()
        r = live_jobs.search_jobs("Staff Nurse", "London", force_refresh=True, creds=("i", "k"), country="gb")
        assert "/jobs/gb/search" in urls[-1][0] and urls[-1][1]["where"] == "London"
        assert r.jobs and r.jobs[0].salary.startswith("GBP ")
        r = live_jobs.search_jobs("Staff Nurse", "Germany", force_refresh=True, creds=("i", "k"), country="de")
        assert "/jobs/de/search" in urls[-1][0] and "where" not in urls[-1][1]   # whole country
        assert r.jobs and r.jobs[0].title.startswith("Krankenpfleger")          # German titles are not dropped
        n = len(urls)
        r = live_jobs.search_jobs("Staff Nurse", "United Arab Emirates", force_refresh=True, creds=("i", "k"), country="other")
        assert len(urls) == n and r.jobs == [] and any("no job index" in e for e in r.errors)
    finally:
        live_jobs.requests = real
        live_jobs.clear_cache()
    gb = live_jobs.board_links("Pharmacist", "Leeds", "gb")
    assert "uk.indeed.com" in gb["Indeed"] and "Naukri" not in gb and "Google Jobs" in gb
    assert "naukri.com/pharmacist-jobs" in live_jobs.board_links("Pharmacist")["Naukri"]
    print("  -> other countries, currency, local-language titles, links OK")


def test_drive_data_age_is_reported():
    bot = PlacementChatbot(today=dt.date(2026, 11, 20), live_search=_fake_live_search)
    r = bot.respond("upcoming drives", bot.new_state())["text"]
    assert "last checked" in r and "old for off-campus" in r
    print("  -> stale drive data is flagged OK")


def test_robustness():
    bot, st = new_bot()
    for msg in ["", "   ", "???", "a" * 500, "TCS " * 50, "🙂"]:
        r = bot.respond(msg, st)
        assert isinstance(r["text"], str) and r["text"]
    print("  -> robustness OK")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(f"[{name}]")
            fn()
    print("\nALL CHATBOT TESTS PASSED")
