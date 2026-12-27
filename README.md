# TN Scheme Chatbot (Knowledge Graph RAG)

An AI-powered chatbot built with Python, FastAPI, Streamlit, and Knowledge Graph RAG (Neo4j / NetworkX) to help users explore and query Tamil Nadu government schemes from `tn.gov.in`.

---

## Architecture & Workflow Flowchart

```mermaid
flowchart TD
    A[TN Govt Schemes Data<br/>tn.gov.in/scheme_list.php] --> B[Data Extraction & Triple Mapping<br/>kg_relations.py]
    B --> C1[Local Graph Store<br/>NetworkX - kg_networkx.py]
    B --> C2[Cloud Graph Store<br/>Neo4j AuraDB - kg_neo4j_aura.py]
    
    U[User Query via Streamlit UI<br/>app.py] --> G1[Input Guardrails<br/>NeMo Guardrails]
    G1 --> API[FastAPI Backend<br/>api.py]
    
    API --> Q[Cypher / Graph Retrieval]
    C1 -.-> Q
    C2 --> Q
    
    Q --> LLM[LLM Response Generation<br/>with Grounded Context]
    LLM --> G2[Output Guardrails<br/>Grounding & Safety Check]
    G2 --> API
    API --> UI[Streamlit Chat Response<br/>+ Expandable Source Graph]
    
    LLM -.-> EV[Evaluation Pipeline<br/>DeepEval - eval_deepeval.py]
