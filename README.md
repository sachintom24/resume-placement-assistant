# Resume classifier and placement assistant

Classifies a resume into one of 20 job categories, checks it against a role (skill gaps and an ATS-style score), compares six machine learning models, lists current job openings, and answers placement questions in a chatbot.

## What it does

- **Classification into 20 categories.** 10 IT roles (Data Scientist, Web Developer, Machine Learning Engineer, Android Developer, Data Analyst, DevOps Engineer, Java Developer, Business Analyst, Network Engineer, HR Recruiter), 6 business and core-engineering roles (Marketing Manager, Financial Analyst, Mechanical Engineer, Civil Engineer, Sales Executive, Content Writer) and 4 added roles: **Staff Nurse, Pharmacist, Electrical Engineer, Electronics Engineer**.
- **Six models.** Logistic Regression, Linear SVM, Multinomial Naive Bayes, Random Forest, K-Nearest Neighbors and Gradient Boosting are trained on the same TF-IDF features. Pick the active model in the sidebar; the Models tab compares all six, and the resume view shows what each model predicts for the resume.
- **Skill gap and ATS audit.** Skills found, skills worth adding, and a 0-100 score (role relevance 30, skills 30, sections 25, contact details 15).
- **Keyword weights.** The words that pushed the result toward the predicted role, read from the Logistic Regression model.
- **Batch screening.** Rank many resumes against one open role and export a CSV.
- **Live openings.** Current listings fetched when you press Search (see below).
- **Placement chatbot.** Works offline for drives, companies, eligibility, interview preparation and role guidance; asks the live source for current openings.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

On first start the app generates a training set and trains the six models (about 20 seconds). To retrain by hand, delete the `models/` folder and `data/labeled_resumes.csv`, or run `python train_model.py`.

## Live openings and how current the data is

There are two kinds of placement information, and they are not equally current.

| Source | How current | Used for |
|---|---|---|
| `data/placement_data.json` (`drives`) | Hand-checked on the date in `drives_last_checked`. Not live. | Fixed drive dates, rolling-hiring notes |
| `live_jobs.py` | Requested when you press Search or ask the chatbot for "current openings" | Real listings, cached for 15 minutes |

The chatbot prints how old the hand-checked drive data is and warns when it is more than 14 days old.

For listings in **every stream** (nursing, pharmacy, engineering, finance, sales, IT and more), add a free Adzuna key from https://developer.adzuna.com. Any one of these works:

1. Paste the App ID and key into **Job search keys (Adzuna)** in the app sidebar (kept for the browser session only).
2. Set environment variables: `ADZUNA_APP_ID` and `ADZUNA_APP_KEY`.
3. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and fill it in.

Every result is checked against the role's title keywords, so a Pharmacist search never shows developer jobs. Without a key, only tech and office roles can fall back to Remotive (remote jobs only); nursing, pharmacy, civil and similar roles show no listings and the Naukri, LinkedIn and Indeed links instead, because those sites run the search themselves.

## Using your college's real data

Company profiles in `data/placement_data.json` (CTC, cutoffs, rounds) are **sample figures**, including those for the hospitals, pharma and engineering employers. Replace the `companies` and `drives` entries with your placement cell's data; no code changes are needed. Drive entries with `"verified": false` have no confirmed live source.

## About the accuracy numbers

The training resumes are generated from templates by `generate_dataset.py`. On full-length resumes every model reaches about 100%, which shows the data is easy, not that the models are equally good. The Models tab adds a stress test that keeps 3% of the words of each test resume; that is where the models separate. Train on real, labelled resumes before quoting any accuracy.

## Files

```
app.py                      Streamlit app (six tabs)
nlp_engine.py               Skill extraction, ATS score, contact parsing, keyword weights
train_model.py              Trains and compares the six models
generate_dataset.py         Synthetic resume generator (20 categories)
chatbot_engine.py           Placement chatbot
live_jobs.py                Live job listings (Adzuna, Remotive) and job-board links
job_descriptions.csv        Keywords and skills for each category
data/placement_data.json    Companies, drives, role guidance
sample_resumes/             Sample .txt resumes
test_chatbot.py             Chatbot and live-jobs tests (offline)
.streamlit/config.toml      Colours and font
```

## Tests

```bash
python test_chatbot.py
```
