# Event Attendance Insights

## Problem and dataset

This Streamlit app helps event organizers review registrations, attendance, and feedback by event and department. It includes a sample CSV copied from the supplied `event_registrations.csv` (150 registration rows). Upload another CSV to analyze it instead.

Required columns:

- `event_name`
- `department`
- `attended` (`Yes` or `No`)
- `feedback_score` (numeric; blank values are allowed)

## Run locally

1. Install dependencies with `pip install -r requirements.txt`.
2. Copy `.env.example` to `.env` and set `GROQ_API_KEY` to a valid Groq API key. Alternatively, configure `GROQ_API_KEY` in Streamlit secrets.
3. Start the app with `streamlit run app.py`.

The app loads `data/sample_event_registrations.csv` until a different CSV is uploaded. AI actions remain unavailable until a key is configured. Never commit `.env` or a real API key.

## AI workflow and prompts

Pandas performs all registration counts, attendance totals and rates, feedback averages, grouping, and filtering. The AI receives only aggregate summary rows needed for the selected output; the full CSV and registration-level records are not sent to the model.

The HOD report uses `prompts/hod_report.txt`. Email drafts use `prompts/thank_you.txt`, `prompts/we_missed_you.txt`, and `prompts/invite.txt`. Email placeholders are validated before the app substitutes the selected event and department. Unsupported or missing placeholders prevent a preview from being shown.

The app calls the Groq API with model `openai/gpt-oss-120b` (OpenAI GPT-OSS 120B hosted by Groq). AI output is a draft and should be reviewed before sending.

## Testing and improvement

| Check | Result |
| --- | --- |
| Automated or manual app tests | Not run, as requested |
| End-to-end test with sample CSV | Not run, as requested |
| Improvement and re-test | No re-test performed; after deployment, verify a valid CSV, empty/wrong CSV errors, dashboard metrics, Groq API failure handling, and placeholder validation. |

## Responsible AI checks

- The model does not calculate metrics; values shown in the dashboard and supplied to AI are calculated by pandas.
- The full dataset and individual registration records are not included in prompts.
- The app checks AI responses for empty output, one-paragraph report format, and required/unsupported email placeholders.
- Emails are drafts only. Review tone, facts, and placeholders before use; the absent-attendee copy is explicitly non-judgmental.
- Do not upload sensitive personal data. The required schema does not include names or email addresses.

## Deployment and submission

- GitHub repository: **Add repository URL after publishing this project.**
- Live Streamlit Community Cloud app: **Add deployed app URL after deployment.**
- In Streamlit Community Cloud, select this repository and `app.py` as the entry point, then add `GROQ_API_KEY` under the app's Settings → Secrets. Do not put the key in source code or commit it.
- Meaningful commit history: create and push commits for the app, prompts, sample data, and documentation when publishing the repository.
