# Retail Insights Assistant (GenAI + Scalable Data System)

## Overview
The Retail Insights Assistant is a GenAI-powered solution designed to analyze large-scale retail sales data, generate automated business insights, and answer ad-hoc analytical questions in natural language. This system demonstrates a POC workflow combining data engineering, LLM integration, multi-agent orchestration, and scalable system design.

---

## Table of Contents
1. [Project Workflow](#project-workflow)
2. [Setup Instructions](#setup-instructions)
3. [Core Components](#core-components)
4. [Usage](#usage)
5. [Scalability Approach](#scalability-approach)
6. [Reference Resources](#reference-resources)

---

## Project Workflow

### 1. Data Preprocessing
- **Script:** `data_preprocessing.py`  
- **Purpose:** Cleans raw sales CSV files.  
- **Operations:**
  - Normalize column names
  - Convert numeric and date columns
  - Remove empty rows and unnecessary columns  
- **Output:** Cleaned CSV files stored in `clean_data/`

---

### 2. Schema Building
- **Script:** `build_schema.py`  
- **Purpose:** Builds a dataset schema for LLM usage.  
- **Operations:**  
  - Reads cleaned CSVs
  - Extracts column names, data types, numeric/string columns, and row counts  
- **Output:** `schema.json` – used by LLM to understand table structure and guide SQL generation

---

### 3. LLM Query & SQL Agent
- **Script:** `agents/nlp_sql_agent.py`  
- **Purpose:** Converts natural language queries into SQL statements using the schema and executes them on cleaned CSVs via DuckDB.  
- **Output:** Query results as structured tables for further analysis

---

### 4. Insights Generation
- **Script:** `agents/insights_agent.py`  
- **Purpose:** Analyzes SQL query results to generate business insights:  
  - Key trends
  - Recommendations
  - Human-readable summaries

---

### 5. Backend Orchestration
- **Script:** `backend.py`  
- **Purpose:** Orchestrates multi-agent workflows using LangGraph:  
  - Branches queries into Q&A Mode or Summarization Mode
  - Maintains conversation state using `InMemorySaver`
  - Generates natural language responses

---

### 6. Frontend Interface
- **Script:** `app.py`  
- **Purpose:** Streamlit-based chat interface for user interaction:  
  - Accepts user queries or summary requests
  - Displays conversation in chat format
  - Integrates with backend assistant for response generation

---

### Workflow Diagram

![Workflow Diagram](images/workflow_diagram.png)

```
Raw CSVs
   │
   ▼
Data Preprocessing → Clean CSVs
   │
   ▼
Schema Builder → schema.json
   │
   ▼
User Query (via Frontend)
   │
   ▼
NLPSQL Agent → Generates SQL → Executes Query
   │
   ▼
Insights Agent → Generates Key Insights
   │
   ▼
Conditional Branch:
   ├─ Q&A Mode → Final Answer Node
   └─ Summarization Mode → Summarization Node
   │
   ▼
AI Response → Streamlit Frontend
```

---

## Setup Instructions

1. **Clone Repository**
```bash
git clone <repo_url>
cd retail-insights-assistant
```

2. **Install Dependencies**
```bash
pip install -r requirements.txt
```

3. **Prepare Dataset**
- Place raw sales CSV files in `data/raw/`  
- Cleaned CSVs will be generated in `clean_data/`

4. **Run Preprocessing**
```bash
python data_preprocessing.py
```

5. **Build Schema**
```bash
python build_schema.py
```

6. **Launch Frontend**
```bash
streamlit run app.py
```

7. **Interact with Assistant**
- Ask questions like:  
  `"Which category had the highest YoY growth in Q3?"`  
- Request summaries:  
  `"Generate a summary of overall sales performance."`

---

## Scalability Approach (100GB+ Datasets)

- **Data Engineering & Preprocessing**
  - Batch or streaming ingestion using PySpark, Dask, or cloud ETL pipelines  
  - Store intermediate clean data in Parquet or Delta Lake for efficient querying  

- **Storage & Indexing**
  - Cloud data warehouses (BigQuery, Snowflake) or data lakes (AWS S3, Azure Data Lake)  
  - Analytical layer: DuckDB or similar for fast querying of large datasets  

- **Retrieval & Query Efficiency**
  - Subset retrieval based on metadata or semantic filters  
  - Vector embeddings for similarity search using FAISS, Pinecone, or ChromaDB  
  - Implement RAG (Retrieval-Augmented Generation) for LLM queries  

- **Model Orchestration**
  - Prompt templates with caching  
  - Multi-agent orchestration using LangGraph  
  - LLM cost optimization and latency control  

- **Monitoring & Evaluation**
  - Metrics for response accuracy, latency, and cost  
  - Fallback strategies for low-confidence LLM responses  

---

## Reference Resources
- [LangGraph Documentation](https://docs.langgraph.com/) – Multi-agent orchestration  
- [DuckDB](https://duckdb.org/) – Embedded analytical SQL engine  
- [Streamlit](https://streamlit.io/) – Interactive web interface  
- [LangChain](https://www.langchain.com/) – LLM workflow orchestration  
- [FAISS](https://faiss.ai/) – Vector similarity search  

---

**Notes for Reproducibility:**
- All scripts follow a sequential workflow: preprocess → schema → LLM query → insights → frontend  
- Conversation state is maintained via `InMemorySaver` for consistent multi-turn interactions  
- Example dataset provided in `Sales Dataset/` 
```

