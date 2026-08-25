# Production-Grade ML Engineering Portfolio Projects

## Project 1: Real-Time Manufacturing Quality Prediction with Streaming Sensor Data

### 1. Real-World Business Problem
**Cost Avoidance Through Predictive Quality Control**

Manufacturing lines lose $50k-$500k per hour during unplanned downtime. Traditional quality control catches defects after production, requiring expensive rework or scrap. A real-time streaming system that predicts quality issues 5-15 minutes before they manifest enables:
- Pre-emptive parameter adjustments (saving 15-30% scrap costs)
- Predictive maintenance scheduling (reducing unplanned downtime by 40%)
- Root cause analysis for systematic improvements
- Compliance documentation for regulated industries (pharma, aerospace, automotive)

**Financial ROI**: For a mid-size manufacturer with $100M annual revenue, a 2% reduction in scrap rate = $2M saved annually. System operating costs ~$150k/year = 13x ROI.

### 2. Production Architecture

```
DATA SOURCES:
├─ Industrial IoT sensors (temperature, pressure, vibration, flow rates)
├─ Vision systems (defect detection cameras)
├─ PLC/SCADA systems (equipment state, cycle times)
└─ Environmental sensors (humidity, particulate count)

STREAMING PIPELINE:
├─ Apache Kafka / AWS Kinesis (data ingestion, 1000+ events/sec)
├─ Apache Flink / Spark Structured Streaming (windowed aggregations)
│  ├─ 30-second tumbling windows for high-frequency features
│  ├─ 5-minute sliding windows for trend detection
│  └─ Session windows for batch-level aggregation
├─ Feature Store (Feast / Tecton)
│  ├─ Online features (low-latency serving <10ms)
│  └─ Offline features (training/batch inference)
└─ Stream processing for data quality checks

MODEL SERVING:
├─ MLflow Model Registry (version control, A/B testing)
├─ Triton Inference Server / TorchServe
│  ├─ Model ensembles (gradient boosting + LSTM)
│  ├─ Auto-scaling (K8s HPA based on queue depth)
│  └─ Latency budget: p99 < 50ms
└─ Redis/KeyDB (prediction cache, feature cache)

MONITORING & ALERTING:
├─ Prometheus + Grafana
│  ├─ Model performance metrics (prediction latency, throughput)
│  ├─ Data quality metrics (missing rates, distribution shifts)
│  └─ Business metrics (defect rates, false positive costs)
├─ Evidently AI / WhyLabs (data drift detection)
├─ Custom drift detection (KS-test on streaming windows)
└─ PagerDuty integration for critical alerts

INFRASTRUCTURE:
├─ Kubernetes (EKS/GKE) for orchestration
├─ Terraform for IaC
├─ ArgoCD for GitOps deployments
├─ Docker multi-stage builds (< 500MB images)
└─ Cost optimization: Spot instances for batch jobs, reserved for critical paths
```

### 3. The "Notebook Bottleneck" Breaker

**Why This Can't Be Done in Jupyter:**

1. **Temporal Dependencies**: Model must handle variable-length sequences of sensor readings with complex temporal patterns (gradual degradation vs. sudden spikes). Requires stateful stream processing impossible to replicate with static CSV files.

2. **Cold Start Problem**: How does the system behave for new product lines with no historical data? Must implement transfer learning from similar products + uncertainty quantification.

3. **Concept Drift at Scale**: Product specifications change quarterly, sensors degrade, seasonal environmental shifts. Requires automated retraining pipelines with champion/challenger models and canary deployments.

4. **Multi-Objective Optimization**: False positives cost $500 (unnecessary line stops), false negatives cost $5,000 (shipped defects + warranty). Threshold tuning isn't static—it varies by product, shift, and current inventory levels.

5. **Operational Constraints**: 
   - Must integrate with existing SCADA/MES systems (OPC-UA protocol)
   - 99.9% uptime requirement (failover strategies)
   - Edge deployment constraints (some factories have limited connectivity)

6. **Data Labeling Challenges**: Ground truth emerges 2-8 hours later (downstream testing). Requires delayed label pipeline and careful train/test splits respecting temporal ordering.

### 4. Concrete Metrics for Success

**Technical KPIs:**
- **Prediction Latency**: p50 < 20ms, p99 < 50ms (SLA requirement)
- **System Availability**: 99.9% uptime (max 43 min downtime/month)
- **Data Freshness**: Model sees sensor data within 500ms of generation
- **Drift Detection**: Alert within 15 minutes of significant distribution shift (KS test p < 0.01)
- **Prediction Accuracy**: AUC > 0.85 (defect prediction), but...

**Business KPIs (the ones that matter):**
- **Scrap Rate Reduction**: 15-30% reduction vs. baseline
- **False Positive Rate**: < 5% (minimize unnecessary line stops)
- **Lead Time**: 10+ minutes advance warning before defect manifestation
- **Cost Savings**: Track actual prevented defects × average defect cost
- **Adoption Rate**: % of production lines using system actively

**Engineering Excellence:**
- **Infrastructure Cost**: < $0.10 per 1000 predictions
- **Deployment Frequency**: Weekly model updates without downtime
- **MTTR**: < 30 minutes from alert to resolution
- **Documentation**: API docs, runbooks, incident post-mortems
- **Reproducibility**: Any model version deployable from Git tag

---

## Project 2: LLMOps RAG System with Multi-Modal Retrieval & Cost-Aware Routing

### 1. Real-World Business Problem
**Enterprise Knowledge Base with Provable Accuracy & Cost Control**

Large enterprises (financial services, healthcare, legal) spend $50-$200 per hour per knowledge worker searching for internal information. Current solutions:
- SharePoint search: 40% of queries fail to find the right document
- Generic ChatGPT: Hallucinates, no source attribution, compliance issues
- Simple RAG: Struggles with tables, charts, multi-hop reasoning, and costs $$$$ at scale

A production RAG system must:
- Handle multi-modal content (PDFs with tables, scanned docs, videos, CAD drawings)
- Provide source attribution for compliance/audit trails
- Route queries cost-effectively (don't use GPT-4 when GPT-3.5 suffices)
- Continuously evaluate and improve retrieval quality
- Scale to millions of documents with sub-second retrieval

**Financial ROI**: 
- 10,000 knowledge workers × 30 min/day saved × $60/hour = $9M annual productivity gain
- Reduced compliance violations (1 violation = $100k-$10M in fines)
- System cost: $300k/year = 30x ROI

### 2. Production Architecture

```
DATA INGESTION PIPELINE:
├─ Multi-format parsers (Unstructured.io, DocAI)
│  ├─ PDFs (text + tables + images)
│  ├─ Office docs (version history preserved)
│  ├─ Videos (transcription + keyframe extraction)
│  └─ Code repositories (AST-aware chunking)
├─ Preprocessing pipeline (Airflow / Prefect)
│  ├─ Document segmentation (semantic chunking, not fixed 512 tokens)
│  ├─ Metadata extraction (author, date, department, sensitivity)
│  └─ Quality filters (remove boilerplate, duplicates)
├─ Embedding generation
│  ├─ Text: Multiple embeddings (OpenAI, Cohere, sentence-transformers)
│  ├─ Images: CLIP embeddings
│  ├─ Tables: Specialized table encoders
│  └─ Batch processing with rate limiting & retry logic
└─ Change Data Capture (CDC) for incremental updates

VECTOR DATABASE & HYBRID SEARCH:
├─ Weaviate / Milvus / Pinecone
│  ├─ Multi-vector indexing (text, image, metadata)
│  ├─ Filtered search (department, date range, doc type)
│  └─ Hybrid search: BM25 + dense retrieval (alpha=0.3)
├─ Postgres for structured metadata
└─ Redis for query cache & rate limiting

INTELLIGENT QUERY ROUTING:
├─ Query classifier (LightGBM)
│  ├─ Features: query length, entities, complexity score
│  ├─ Routes to: GPT-4, GPT-3.5, local model, or SQL
│  └─ Cost-aware routing: 70% queries use cheaper models
├─ Multi-stage retrieval
│  ├─ Stage 1: Fast semantic search (top 100 candidates)
│  ├─ Stage 2: Reranker (Cohere, cross-encoder) → top 10
│  ├─ Stage 3: LLM-based final filtering
│  └─ Adaptive: Skip stages based on query confidence
└─ Query rewriting (handling typos, expanding acronyms)

LLM SERVING & PROMPT MANAGEMENT:
├─ LiteLLM (unified API for OpenAI, Anthropic, local models)
├─ Prompt versioning (LangSmith / Prompt Layer)
│  ├─ A/B testing frameworks
│  ├─ Prompt templates with validation
│  └─ Rollback capability
├─ Response generation
│  ├─ Streaming responses for UX
│  ├─ Citation injection with source links
│  ├─ Confidence scoring (hallucination detection)
│  └─ Response caching (exact & semantic cache)
└─ Guardrails (NeMo Guardrails, Llama Guard)

EVALUATION & MONITORING:
├─ Offline evaluation suite
│  ├─ RAG metrics: context relevance, answer faithfulness, answer relevance
│  ├─ RAGAS, TruLens, DeepEval frameworks
│  ├─ LLM-as-judge (GPT-4 evaluating responses)
│  └─ Human eval on stratified sample (100 queries/week)
├─ Online monitoring
│  ├─ User feedback (thumbs up/down, follow-up questions = bad answer)
│  ├─ Retrieval metrics (MRR, NDCG, latency)
│  ├─ LLM metrics (tokens used, cost per query, latency)
│  └─ Business metrics (deflection rate from support tickets)
├─ Cost tracking dashboard
│  ├─ Cost per query by route
│  ├─ Daily/weekly spend with forecasting
│  └─ ROI calculation per department
└─ Continuous improvement
   ├─ Failed query analysis (weekly review)
   ├─ Automated synthetic test set generation
   └─ Feedback loop to fine-tune reranker

INFRASTRUCTURE:
├─ FastAPI backend (async, 500+ concurrent requests)
├─ Load balancer with geographic routing
├─ Kubernetes with node pools for GPU workloads
├─ Celery for async tasks (embedding generation, evaluation)
└─ OpenTelemetry for distributed tracing
```

### 3. The "Notebook Bottleneck" Breaker

**Why This Requires Production Engineering:**

1. **Evaluation Complexity**: RAG quality isn't a single metric. Must simultaneously optimize:
   - Retrieval precision/recall (IR metrics)
   - Answer faithfulness (no hallucinations)
   - Answer relevance (addresses the question)
   - Latency (< 3 seconds for user experience)
   - Cost (per-query economics)
   
   Requires custom evaluation harness with LLM judges, human labelers, and A/B testing infrastructure.

2. **Data Heterogeneity**: Real enterprise docs aren't clean text:
   - Scanned PDFs with varying quality
   - Tables that break standard chunking
   - Figures that require visual understanding
   - Documents referencing other documents (need graph-based retrieval)
   - Access control (not all users can see all docs)

3. **The Routing Intelligence**: Cost optimization requires:
   - Real-time query complexity assessment
   - Historical performance tracking per route
   - Fallback logic when primary model fails
   - Confidence calibration (when to refuse vs. answer)
   - This is a meta-model problem that evolves with usage

4. **Multi-Hop Reasoning**: 30% of queries require synthesizing information across multiple documents. Can't be solved with simple top-k retrieval—requires iterative retrieval with query decomposition.

5. **Living System**: Documents change, new departments onboard, query patterns shift seasonally. Requires:
   - Incremental index updates (not full rebuilds)
   - Monitoring for semantic drift in queries
   - Automated retraining of reranker on user feedback
   - Shadow mode for testing new retrieval strategies

6. **Compliance & Explainability**: Must log:
   - Exact prompt sent to LLM
   - Retrieved chunks with scores
   - User identity and timestamp
   - Cost attribution
   - All for audit trails (keep 7 years for some industries)

### 4. Concrete Metrics for Success

**Retrieval Quality (Offline):**
- **MRR@10**: > 0.75 (Mean Reciprocal Rank)
- **NDCG@10**: > 0.80 (Normalized Discounted Cumulative Gain)
- **Context Precision**: > 0.85 (% of retrieved chunks actually used)
- **Context Recall**: > 0.90 (% of needed info successfully retrieved)

**Response Quality:**
- **Faithfulness Score**: > 0.90 (answer grounded in retrieved docs)
- **Answer Relevance**: > 0.85 (addresses user question)
- **Citation Accuracy**: 100% (every claim links to source)
- **Hallucination Rate**: < 5% (measured via LLM judges + sampling)

**User Experience:**
- **User Satisfaction**: > 4.0/5.0 on helpful/not helpful
- **Deflection Rate**: 40%+ of queries that would've been support tickets
- **Follow-up Question Rate**: < 20% (low rate = good first answer)
- **Time to Answer**: < 3 seconds (p95)

**Cost Efficiency:**
- **Cost per Query**: < $0.05 average (vs. $0.30 for naive GPT-4 approach)
- **Router Accuracy**: > 85% (cheap model used when sufficient)
- **Cache Hit Rate**: > 30% (semantic + exact caching)
- **Embedding Cost**: < $100/month (incremental updates, not full reindex)

**System Reliability:**
- **API Availability**: 99.95% (max 22 min downtime/month)
- **Rate Limit Handling**: Graceful degradation, no user-facing errors
- **Disaster Recovery**: RPO < 1 hour, RTO < 4 hours
- **Scalability**: Linear cost scaling up to 10M queries/month

**Business Impact:**
- **Productivity Gain**: 25+ min/day saved per user (measured via survey)
- **Document Findability**: 70%+ success rate (vs. 40% baseline)
- **Compliance**: Zero violations attributable to system
- **Adoption**: 60%+ of target users active monthly

---

## Project 3: Predictive Resource Allocation for Cloud Cost Optimization with RL

### 1. Real-World Business Problem
**Autonomous Cloud Cost Reduction Through RL-Based Auto-Scaling**

Cloud spending is the #2 operating expense for tech companies (after payroll), with 30-40% waste from over-provisioning. Current auto-scaling solutions:
- Reactive (scale after load spikes, causing latency/errors)
- Rule-based (if CPU > 80% → scale up) with manual threshold tuning
- No cost awareness (use expensive instances unnecessarily)
- Don't learn from patterns (weekend traffic, campaign launches, seasonal trends)

An RL-based system learns optimal resource allocation policies:
- **Predictive scaling**: Scale up 5-10 minutes before traffic spike (based on leading indicators)
- **Cost-performance tradeoffs**: Automatically choose instance types balancing cost/latency SLAs
- **Multi-objective optimization**: Minimize cost + latency + startup overhead simultaneously
- **Continuous learning**: Adapts to changing traffic patterns without manual retuning

**Financial ROI**: 
- Typical mid-size SaaS company: $2M annual cloud spend
- 20-35% reduction = $400k-$700k saved annually
- System cost: $80k/year (engineers + infrastructure) = 5-9x ROI

### 2. Production Architecture

```
DATA COLLECTION LAYER:
├─ Metrics ingestion (Prometheus, CloudWatch, Datadog)
│  ├─ Infrastructure: CPU, memory, network I/O, disk I/O per service
│  ├─ Application: Request latency, error rates, queue depths, active connections
│  ├─ Business: User activity, API call patterns, feature usage
│  └─ Cost: Per-instance pricing, spot market prices, reserved instance utilization
├─ External signals
│  ├─ Calendar data (holidays, weekends, end-of-month)
│  ├─ Marketing calendar (campaign launches, email blasts)
│  ├─ Weather data (for weather-sensitive apps)
│  └─ Social media trends (for consumer apps)
└─ Streaming pipeline (Kafka → TimescaleDB for time-series storage)

FEATURE ENGINEERING PIPELINE:
├─ Real-time features (last 5 min, 15 min, 1 hour)
│  ├─ Statistical: mean, std, min, max, percentiles
│  ├─ Trends: rate of change, acceleration
│  └─ Seasonality: hour-of-day, day-of-week embeddings
├─ Lagged features (1 week ago, 2 weeks ago same time)
├─ Event features (upcoming scheduled events, recent deploys)
├─ Cost features (current spot prices, reserved capacity availability)
└─ Feature store (Feast) with < 10ms online serving

FORECASTING MODELS (Multi-Horizon):
├─ Short-term (5-30 min): LSTM + Attention
├─ Medium-term (1-6 hours): Temporal Fusion Transformer
├─ Long-term (1-7 days): Prophet + XGBoost ensemble
└─ Uncertainty quantification: Quantile regression for prediction intervals

RL AGENT ARCHITECTURE:
├─ Algorithm: Soft Actor-Critic (SAC) / TD3 / PPO
│  ├─ Continuous action space: target instance counts per service
│  ├─ State: Current resources + forecasted load + cost signals + constraints
│  ├─ Reward: -1 * (infrastructure_cost + latency_penalty + SLA_violations)
│  └─ Safety constraints: Never scale below minimum threshold
├─ Multi-agent coordination
│  ├─ Separate agents per microservice (10-50 services)
│  ├─ Centralized critic (coordination signals)
│  └─ Communication via learned embedding space
├─ Training infrastructure
│  ├─ Offline RL (Batch-Constrained Q-Learning) on historical data
│  ├─ Safe exploration: Shadow mode before live deployment
│  ├─ Simulator environment (replay real traffic patterns)
│  └─ Continuous learning: Online fine-tuning with safeguards
└─ Model versioning: MLflow with A/B testing

DECISION & EXECUTION LAYER:
├─ Policy serving (TorchServe, < 100ms inference)
├─ Safety wrapper
│  ├─ Constraint satisfaction: Min/max instance bounds
│  ├─ Rate limiting: Max scaling velocity (no more than 2x per 5 min)
│  ├─ Anomaly detection: Override RL if predictions out-of-distribution
│  └─ Manual override capability (incident response)
├─ Orchestration
│  ├─ Kubernetes HPA with custom metrics
│  ├─ AWS EC2 Auto Scaling Groups
│  ├─ Spot instance bidding strategy
│  └─ Terraform for declarative scaling policies
└─ Execution tracking (audit log of all scaling decisions)

MONITORING & EVALUATION:
├─ Policy performance dashboard
│  ├─ Cost metrics: Daily spend, cost per request, savings vs. baseline
│  ├─ Latency: p50, p95, p99 response times
│  ├─ Reliability: Error rate, SLA compliance (p99 < 200ms)
│  ├─ Efficiency: Resource utilization (CPU, memory)
│  └─ Scaling behavior: Scale-up lead time, overprovisioning %
├─ Counterfactual analysis
│  ├─ What would reactive auto-scaling have done?
│  ├─ Cost comparison with baseline policy
│  └─ SLA violation comparison
├─ RL agent diagnostics
│  ├─ Exploration vs exploitation rate
│  ├─ Value function estimates (debugging overconfidence)
│  ├─ Action distribution (detect degenerate policies)
│  └─ Reward decomposition (cost vs latency vs violations)
└─ Incident correlation (did scaling decision cause/prevent issue?)

SAFETY & GOVERNANCE:
├─ Circuit breakers (revert to baseline if anomalies detected)
├─ Gradual rollout (A/B test on 5% → 25% → 100% traffic)
├─ Automated rollback on SLA violations
└─ Weekly review: RL decisions vs human operators
```

### 3. The "Notebook Bottleneck" Breaker

**Why RL at Scale Requires Production Engineering:**

1. **Delayed & Noisy Rewards**: 
   - Cost data arrives with 4-24 hour delay (cloud billing lag)
   - Latency impact shows up minutes after scaling decision
   - SLA violations may be triggered by factors outside your control (upstream API failures)
   - Requires credit assignment through time with confounding variables

2. **Non-Stationarity**: 
   - Traffic patterns evolve (new features, marketing campaigns, competitor actions)
   - Cost landscape changes (spot prices fluctuate, new instance types released)
   - Application performance changes (code deploys, database migrations)
   - RL agent must adapt online without catastrophic forgetting

3. **Multi-Constraint Optimization**:
   - Hard constraint: Never violate SLA (99th percentile latency < 200ms)
   - Soft constraint: Minimize cost
   - Operational constraint: Minimize scaling frequency (thrashing is expensive)
   - Cannot be reduced to single scalar reward—requires constrained RL

4. **Safe Exploration**:
   - Can't explore naively in production (under-provisioning → outage)
   - Must bootstrap from offline data (batch-constrained RL)
   - Shadow mode testing with traffic replay
   - Gradual policy rollout with automatic reversion

5. **Multi-Service Coordination**:
   - 10-50 microservices with interdependencies
   - Scaling frontend impacts backend load
   - Database scaling has different cost/latency tradeoffs than compute
   - Requires multi-agent RL with communication/coordination

6. **Counterfactual Evaluation**:
   - Can't A/B test easily (can't run two different scaling policies simultaneously)
   - Must use off-policy evaluation techniques
   - Requires simulator that accurately models production behavior
   - Simulator must be continuously validated against real data

### 4. Concrete Metrics for Success

**Cost Efficiency:**
- **Cost Reduction**: 20-35% vs. reactive baseline auto-scaling
- **Cost per Request**: 30%+ reduction in unit economics
- **Spot Instance Utilization**: 60%+ of compute on spot (vs. 20% typical)
- **Reserved Instance Waste**: < 5% (better long-term forecasting)
- **Idle Resource Time**: < 10% (faster scale-down decisions)

**Performance Maintenance:**
- **SLA Compliance**: 99.9% of requests meet latency target (no regression vs. baseline)
- **Error Rate**: < 0.1% (same as baseline or better)
- **Scale-Up Lead Time**: 5-10 minutes before traffic spike (vs. 0 for reactive)
- **Cold Start Impact**: < 1% requests affected by scaling events

**RL Agent Quality:**
- **Reward Improvement**: 40%+ higher cumulative reward vs. baseline policy
- **Value Function Accuracy**: TD error < 0.1 (well-calibrated)
- **Policy Stability**: < 5% week-over-week action distribution change (no oscillation)
- **Sample Efficiency**: Reach target performance with < 30 days of data

**System Reliability:**
- **False Positive Rate**: < 5% of scaling decisions unnecessary (counterfactual analysis)
- **False Negative Rate**: < 2% of needed scale-ups missed
- **Circuit Breaker Triggers**: < 1 per month (agent stays within safe bounds)
- **Manual Override Rate**: < 5% of time (human operators trust the system)

**Business Impact:**
- **Annual Cost Savings**: $400k-$700k for $2M cloud spend
- **Developer Time Saved**: 20+ hours/month not manually tuning auto-scaling
- **Incident Reduction**: 50%+ fewer capacity-related incidents
- **Customer Experience**: No degradation in p95/p99 latency

**Engineering Excellence:**
- **Training Time**: < 6 hours for full policy update (enables daily retraining)
- **Inference Latency**: < 100ms for policy decision (< 1% overhead)
- **Model Size**: < 50MB (can deploy to edge/gateway if needed)
- **Deployment Frequency**: Weekly policy updates without downtime
- **Rollback Time**: < 5 minutes to previous policy version

---

## Summary Comparison

| Dimension | Project 1 (Manufacturing) | Project 2 (LLMOps RAG) | Project 3 (Cloud RL) |
|-----------|---------------------------|------------------------|----------------------|
| **Core Gap Addressed** | Streaming ML at edge | LLM evaluation & cost control | Decision system ownership |
| **Deployment Complexity** | High (edge + cloud hybrid) | Medium (cloud-native) | High (multi-constraint RL) |
| **Data Freshness Requirement** | Real-time (< 1 sec) | Near real-time (< 3 sec) | Real-time (< 1 min) |
| **Primary Technical Challenge** | Temporal modeling + concept drift | Multi-modal retrieval + eval harness | Safe exploration + credit assignment |
| **Cost Sensitivity** | Medium (inference cost matters) | High (LLM API costs dominate) | Extreme (cost IS the objective) |
| **Demonstrable ROI** | 13x (scrap reduction) | 30x (productivity) | 5-9x (direct cost savings) |
| **Interview Appeal** | IoT + streaming + ML | Modern AI stack + LLMs | RL + systems thinking |

---

## How to Build These Projects

### Phase 1: MVP (Weeks 1-4)
- **Manufacturing**: Simulate streaming data from Kaggle manufacturing datasets, build Kafka pipeline, deploy simple model
- **RAG**: Use company's own documentation, build basic retrieval, implement evaluation harness
- **Cloud RL**: Use AWS/GCP billing data + CloudWatch metrics, train offline RL agent, shadow mode

### Phase 2: Production-Grade (Weeks 5-8)
- Add monitoring, drift detection, A/B testing infrastructure
- Implement cost tracking and ROI dashboards
- Write comprehensive documentation + runbooks

### Phase 3: Portfolio Presentation (Week 9-10)
- Record demo video showing: architecture diagram, live system, dashboards, cost analysis
- Write technical blog post explaining design decisions
- Prepare "incident response" simulation (how system handles edge cases)

### Key Differentiators for Resume/Interview:
1. **Talk in terms of business metrics first**, technical metrics second
2. **Show cost awareness** in every design decision
3. **Demonstrate operational thinking**: monitoring, incident response, rollback strategies
4. **Prove system reliability**: uptime, error handling, graceful degradation
5. **Highlight engineering tradeoffs**: Why not just use X? Because Y cost/latency/complexity...

These projects show you understand that **ML engineering is about building reliable decision systems that create business value**, not just training models to high accuracy on Kaggle datasets.
