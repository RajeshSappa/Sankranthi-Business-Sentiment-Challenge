import os
import json
import logging
from datetime import date
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from dotenv import load_dotenv
from pydantic import BaseModel, Field, HttpUrl
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from tavily import TavilyClient

# ------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

STATES = [
    "Andhra Pradesh",
    "Telangana",
    "Tamil Nadu",
    "Kerala",
    "Karnataka"
]

REGIONS = {
    "Andhra Pradesh": [
        "Vijayawada", "Guntur", "Godavari",
        "Visakhapatnam", "Tirupati", "Kurnool"
    ],
    "Telangana": [
        "Hyderabad", "Warangal", "Karimnagar",
        "Nizamabad", "Khammam"
    ],
    "Tamil Nadu": [
        "Chennai", "Coimbatore", "Madurai",
        "Thanjavur", "Salem"
    ],
    "Kerala": [
        "Kochi", "Thrissur", "Palakkad",
        "Kozhikode", "Idukki"
    ],
    "Karnataka": [
        "Bengaluru", "Mysuru", "Mandya",
        "Hubballi-Dharwad", "Belagavi"
    ]
}

# ------------------------------------------------
# 2. PYDANTIC INPUT VALIDATION
# ------------------------------------------------

class EvidenceItem(BaseModel):
    id: str
    state: Literal[
        "Andhra Pradesh",
        "Telangana",
        "Tamil Nadu",
        "Kerala",
        "Karnataka"
    ]
    region: str
    category: Literal[
        "cultural",
        "business",
        "harvesting",
        "tourism"
    ]
    source_name: str
    source_url: HttpUrl
    published_at: str
    observation: str
    metric: str
    value: float | None = None


class EvidenceBatch(BaseModel):
    collection_period: str
    evidence: list[EvidenceItem]


# ------------------------------------------------
# 3. OUTPUT JSON SCHEMA
# ------------------------------------------------

SentimentLabel = Literal[
    "Positive",
    "Negative",
    "Neutral",
    "Mixed",
    "Insufficient data"
]


class Sentiment(BaseModel):
    label: SentimentLabel
    confidence: float = Field(ge=0, le=1)
    insights: list[str] = Field(default_factory=list)


class RegionReport(BaseModel):
    region: str
    cities: list[str]
    business_segments: list[str]


class StateReport(BaseModel):
    state: str
    business_regions: list[RegionReport]
    cultural_sentiment: Sentiment
    business_sentiment: Sentiment
    harvesting_sentiment: Sentiment
    business_opportunities: list[str]
    business_risks: list[str]
    evidence_ids: list[str]


class DataSource(BaseModel):
    name: str
    url: str
    purpose: str


class OverallSentiment(BaseModel):
    cultural: Sentiment
    business: Sentiment
    harvesting: Sentiment


class DataQuality(BaseModel):
    collection_period: str
    states_covered: int
    evidence_count: int
    limitations: list[str]


class SankranthiReport(BaseModel):
    festival: dict
    overall_sentiment: OverallSentiment
    state_reports: list[StateReport]
    data_sources: list[DataSource]
    data_quality: DataQuality


# ------------------------------------------------
# 4. LOAD AND VALIDATE EVIDENCE
# ------------------------------------------------

def load_evidence(file_path):

    with open(file_path, "r", encoding="utf-8") as file:
        raw_data = json.load(file)

    batch = EvidenceBatch.model_validate(raw_data)

    ids = [item.id for item in batch.evidence]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate evidence IDs found")

    return batch


# ------------------------------------------------
# 5. IDENTIFY BUSINESS REGIONS
# ------------------------------------------------

def get_business_regions():

    result = {}

    for state in STATES:
        result[state] = {
            "regions": REGIONS[state],
            "business_segments": [
                "Agriculture",
                "Retail",
                "Food and Groceries",
                "Textiles",
                "Tourism",
                "Transportation"
            ]
        }

    return result


# ------------------------------------------------
# 6. INITIALIZE GEMINI MODEL
# ------------------------------------------------

def initialize_model(model_name: str | None = None):

    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise ValueError("GOOGLE_API_KEY is missing")

    selected_model = model_name or os.getenv(
        "GEMINI_MODEL",
        "gemini-3-flash-preview"
    )

    llm = ChatGoogleGenerativeAI(
        model=selected_model,
        temperature=0,
        api_key=api_key,
        max_retries=0,
        timeout=180
    )

    return llm.with_structured_output(
        SankranthiReport,
        method="json_schema"
    )


# ------------------------------------------------
# 7. CREATE ANALYSIS PROMPT
# ------------------------------------------------

def create_prompt():

    system_message = """
    You are a South Indian cultural, business and
    agricultural market intelligence analyst.

    Analyze the upcoming January 2027 Sankranthi
    festival across five South Indian states.

    Tasks:

    1. Identify business regions in each state.
    2. Analyze cultural festival sentiment.
    3. Analyze retail and consumer sentiment.
    4. Analyze agricultural and harvesting sentiment.
    5. Identify business opportunities and risks.
    6. Compare all five states.
    7. Consolidate findings into the required schema.

    Important rules:

    - Use only supplied evidence for factual findings.
    - Never invent market statistics or prices.
    - Do not assume that a missing observation is negative.
    - Report insufficient data when evidence is unavailable.
    - Distinguish facts from forecasts.
    - Use exact evidence IDs from the input.
      Every evidence_id is tied to its evidence item's state.
      Never use an evidence ID in a state_report for any other state.
    - Only include a data source if the exact source name and URL
      both appear together in the supplied evidence.
    - Sentiment confidence must be between 0 and 1.
    - Treat conflicting observations as mixed sentiment.
    - Include all five states in the report.
    - Provide concise evidence-based explanations.
    - Consider regional language and cultural differences.
    - Return results matching the required JSON schema.
    """

    human_message = """
    Festival: Sankranthi 2027

    Analysis date: {analysis_date}

    States and business regions:
    {regions}

    Verified source evidence:
    {evidence}

    Collection period:
    {collection_period}

    Analyze and consolidate the findings.
    """

    return ChatPromptTemplate.from_messages([
        ("system", system_message),
        ("human", human_message)
    ])


# ------------------------------------------------
# 8. RUN SENTIMENT ANALYSIS
# ------------------------------------------------

def analyze_sentiment(batch):

    prompt = create_prompt()

    input_data = {
        "analysis_date": date.today().isoformat(),
        "regions": json.dumps(
            get_business_regions(),
            ensure_ascii=False
        ),
        "evidence": json.dumps(
            [item.model_dump(mode="json")
             for item in batch.evidence],
            ensure_ascii=False
        ),
        "collection_period": batch.collection_period
    }

    configured_model = os.getenv("GEMINI_MODEL")
    model_candidates = [
        configured_model,
        "gemini-3.1-flash-lite-preview",
        "gemini-3.1-flash-lite",
        "gemini-3-flash-preview"
    ]
    model_candidates = list(dict.fromkeys(
        model for model in model_candidates if model
    ))

    last_error = None

    for model_name in model_candidates:
        try:
            llm = initialize_model(model_name)
            chain = prompt | llm

            for attempt in range(2):
                try:
                    logging.info(
                        "Gemini analysis with %s (attempt %s)",
                        model_name,
                        attempt + 1
                    )

                    response = chain.invoke(input_data)

                    if not isinstance(response, SankranthiReport):
                        response = SankranthiReport.model_validate(
                            response
                        )

                    return response

                except Exception as error:
                    last_error = error
                    logging.warning(
                        "Model %s attempt %s failed: %s",
                        model_name,
                        attempt + 1,
                        type(error).__name__
                    )

        except Exception as error:
            last_error = error
            logging.warning(
                "Could not initialize model %s: %s",
                model_name,
                type(error).__name__
            )

    raise RuntimeError(
        "Gemini analysis failed with all available model fallbacks"
    ) from last_error


# ------------------------------------------------
# 9. VALIDATE FINAL REPORT
# ------------------------------------------------

def validate_report(report, batch):

    reported_states = {
        item.state for item in report.state_reports
    }

    missing_states = set(STATES) - reported_states

    if missing_states:
        raise ValueError(
            f"Missing states: {missing_states}"
        )

    if len(report.state_reports) != len(STATES):
        raise ValueError(
            "Report must contain exactly five state reports"
        )

    evidence_by_id = {
        item.id: item for item in batch.evidence
    }

    for state_report in report.state_reports:
        state_report.evidence_ids = list(dict.fromkeys(
            evidence_id
            for evidence_id in state_report.evidence_ids
            if evidence_id in evidence_by_id
            and evidence_by_id[evidence_id].state
            == state_report.state
        ))

    valid_source_pairs = {
        (str(item.source_url), item.source_name)
        for item in batch.evidence
    }

    report.data_sources = [
        source
        for source in report.data_sources
        if (source.url, source.name) in valid_source_pairs
    ]

    report.data_quality.states_covered = len(STATES)
    report.data_quality.evidence_count = len(batch.evidence)

    return report


# ------------------------------------------------
# 10. SAVE FINAL JSON
# ------------------------------------------------

def save_report(report):

    project_dir = Path(__file__).resolve().parent
    report_data = report.model_dump(mode="json")

    output_files = (
        project_dir / "output.json",
        project_dir / "sankranthi_sentiment_report.json"
    )

    for output_file in output_files:
        temporary_file = output_file.with_suffix(".json.tmp")

        with temporary_file.open("w", encoding="utf-8") as file:
            json.dump(
                report_data,
                file,
                indent=4,
                ensure_ascii=False
            )
            file.write("\n")

        temporary_file.replace(output_file)
        logging.info("Report overwritten: %s", output_file)


# ------------------------------------------------
# 11. RESEARCH EVIDENCE
# ------------------------------------------------

def research_evidence(project_dir: Path) -> EvidenceBatch:

    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise ValueError(
            "TAVILY_API_KEY is missing. Add it to the .env file."
        )

    client = TavilyClient(api_key=api_key)
    today = date.today().isoformat()
    evidence_items = []
    seen_urls = set()

    category_queries = {
        "cultural": "cultural festivals traditions celebrations",
        "business": "festival retail consumer spending business opportunities",
        "harvesting": "harvest crop agriculture mandi market arrivals"
    }

    for state in STATES:
        for category, topic in category_queries.items():
            query = (
                f"Sankranthi 2027 {state} {topic} "
                "2026 India official report data"
            )

            try:
                results = client.search(
                    query=query,
                    search_depth="advanced",
                    max_results=2,
                    topic="news"
                )
                logging.info("Tavily research: %s / %s", state, category)

                for result in results.get("results", []):
                    source_url = str(result.get("url", "")).strip()
                    observation = str(result.get("content", "")).strip()

                    if not source_url or not observation:
                        continue
                    if not source_url.startswith(("http://", "https://")):
                        continue
                    if source_url in seen_urls:
                        continue

                    seen_urls.add(source_url)
                    parsed = urlparse(source_url)
                    source_name = parsed.netloc.removeprefix("www.")

                    evidence_items.append(EvidenceItem(
                        id=f"T{len(evidence_items) + 1:03d}",
                        state=state,
                        region=REGIONS[state][0],
                        category=category,
                        source_name=source_name,
                        source_url=source_url,
                        published_at=today,
                        observation=observation,
                        metric="Tavily web research",
                        value=None
                    ))

            except Exception as error:
                logging.warning(
                    "Tavily search failed for %s / %s: %s",
                    state,
                    category,
                    type(error).__name__
                )

    if not evidence_items:
        raise RuntimeError("Tavily returned no usable evidence")

    batch = EvidenceBatch(
        collection_period=f"{today}",
        evidence=evidence_items
    )

    evidence_file = project_dir / "evidence.json"
    with evidence_file.open("w", encoding="utf-8") as file:
        json.dump(
            batch.model_dump(mode="json"),
            file,
            indent=4,
            ensure_ascii=False
        )

    logging.info(
        "Tavily evidence saved: %s items",
        len(evidence_items)
    )

    return batch


# ------------------------------------------------
# 12. MAIN EXECUTION
# ------------------------------------------------

def main():

    try:
        logging.info("Starting Sankranthi analysis")

        project_dir = Path(__file__).resolve().parent
        batch = research_evidence(project_dir)

        report = analyze_sentiment(batch)

        report = validate_report(report, batch)

        save_report(report)

        print("\nAnalysis completed successfully!")
        print(
            json.dumps(
                report.model_dump(mode="json"),
                indent=4,
                ensure_ascii=False
            )
        )

    except FileNotFoundError:
        logging.error("Evidence file not found")

    except json.JSONDecodeError:
        logging.error("Invalid JSON input file")

    except ValueError as error:
        logging.error("Validation error: %s", error)

    except Exception:
        logging.exception("Unexpected application error")


if __name__ == "__main__":
    main()



