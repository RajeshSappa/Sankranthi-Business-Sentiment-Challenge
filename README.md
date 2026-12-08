# Sankranthi Business Sentiment Analysis

This project creates an evidence-based sentiment report for the Sankranthi 2027 festival across five South Indian states:

- Andhra Pradesh
- Telangana
- Tamil Nadu
- Kerala
- Karnataka

The application researches cultural, business, and harvesting topics, sends the collected evidence to a Google Gemini model, and produces a structured JSON report covering business opportunities, risks, regions, and sentiment.

## What the Application Does

1. Searches the web through Tavily.
2. Collects up to two relevant news or article results for:
   - Cultural topics
   - Business and retail topics
   - Harvesting and agriculture topics
3. Searches each topic in all five states.
4. Saves the collected evidence in `evidence.json`.
5. Uses Google Gemini to analyze the evidence.
6. Validates the generated report.
7. Saves the final report to:
   - `output.json`
   - `sankranthi_sentiment_report.json`

The project includes safeguards against duplicate evidence IDs and verifies that evidence used in a state report belongs to that state.

## Key Files

| File | Purpose |
|---|---|
| `main.py` | Runs web research, Gemini analysis, validation, and report generation. |
| `evidence.json` | Source evidence collected by Tavily. |
| `output.json` | Final generated sentiment report. |
| `sankranthi_sentiment_report.json` | Copy of the final report. |
| `requirements.txt` | Python dependencies. |
| `.gitignore` | Prevents local environment files and caches from being committed. |

## Requirements

- Python 3.10 or newer
- A Google Gemini API key
- A Tavily API key

## Setup

### 1. Create a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

### 3. Add API keys

Create a `.env` file in the project folder:

```dotenv
GOOGLE_API_KEY=your_google_api_key
TAVILY_API_KEY=your_tavily_api_key
GEMINI_MODEL=gemini-3-flash-preview
```

`GEMINI_MODEL` is optional. If it is omitted, the application uses `gemini-3-flash-preview` and may try alternative supported models if that model fails.

> Do not commit `.env` or expose API keys in source code or documentation.

## Run the Analysis

From the project folder, run:

```powershell
python main.py
```

The application will:

- search for evidence,
- overwrite `evidence.json`,
- analyze the findings,
- validate the report, and
- overwrite both JSON report files.

## Report Structure

The final report contains:

- Festival name and 2027 dates
- Overall cultural sentiment
- Overall business sentiment
- Overall harvesting sentiment
- A separate report for each of the five states
- Business regions and cities
- Business segments
- Opportunities and risks
- Evidence IDs used for each state
- Source names and URLs
- Data quality and limitations

Sentiment labels are:

- `Positive`
- `Negative`
- `Neutral`
- `Mixed`
- `Insufficient data`

## Example Output Sections

```json
{
  "overall_sentiment": {
    "cultural": {
      "label": "Positive",
      "confidence": 0.95
    },
    "business": {
      "label": "Mixed",
      "confidence": 0.75
    }
  }
}
```

Confidence values range from `0` to `1`. They indicate the model's confidence in the reported sentiment, not a statistical probability.

## Evidence and Accuracy

The Gemini prompt instructs the model to:

- use only supplied evidence for factual claims,
- not invent market statistics or prices,
- report `Insufficient data` when evidence is missing,
- distinguish observations from forecasts,
- treat conflicting observations as mixed sentiment, and
- use evidence IDs only for the correct state.

Important limitation: automated web search results can include incomplete, outdated, or low-quality sources. Generated conclusions should be reviewed before business or policy decisions.

## Troubleshooting

### `GOOGLE_API_KEY is missing`

Create or update `.env` and verify that `GOOGLE_API_KEY` is present.

### `TAVILY_API_KEY is missing`

Create or update `.env` and verify that `TAVILY_API_KEY` is present.

### Gemini analysis fails

The application automatically tries available fallback model names. If all attempts fail, check:

- API key validity,
- Gemini API quota,
- model availability for the account, and
- network connectivity.

### No usable evidence is returned

Check the Tavily API key, account quota, and network connection. The application stops if Tavily does not return usable HTTP/HTTPS search results.