"""
generate_dataset.py
Generates a realistic, diverse dataset of labeled resumes across 20 job categories.
Each resume contains realistic sections: Summary, Technical Skills, Experience, Projects, and Education.
"""

import os
import random
import pandas as pd

CATEGORIES = {
    "Data Scientist": {
        "titles": ["Senior Data Scientist", "Data Scientist", "Lead AI/Data Scientist", "Machine Learning & Data Scientist"],
        "core_skills": [
            "Python", "R", "SQL", "Pandas", "NumPy", "Scikit-learn", "TensorFlow", "PyTorch",
            "Data Analysis", "Data Visualization", "Matplotlib", "Seaborn", "Statistical Modeling",
            "Hypothesis Testing", "A/B Testing", "Feature Engineering", "Random Forest", "XGBoost",
            "Time Series Forecasting", "Clustering", "NLP", "Spacy", "NLTK", "Jupyter", "Spark",
            "MLflow", "Git", "Docker", "AWS", "BigQuery"
        ],
        "project_templates": [
            "Customer Churn Prediction: Built end-to-end classification pipeline using XGBoost and Scikit-learn, improving retention by 18%. Deployed via Flask REST API.",
            "Demand Forecasting Model: Engineered time series models using ARIMA and Prophet on 5M+ transaction records in SQL and BigQuery, reducing inventory costs by 12%.",
            "NLP Sentiment Analyzer: Fine-tuned transformer models for customer review categorization, extracting key topic clusters using Spacy and LDA.",
            "Credit Risk Scoring: Developed statistical regression and ensemble models with cross-validation, feature importance attribution, and automated data wrangling in Pandas."
        ],
        "experience_bullets": [
            "Led data science initiatives, designing predictive machine learning models in Python and Scikit-learn to solve complex business problems.",
            "Performed exploratory data analysis (EDA) and hypothesis testing on large datasets using Pandas, NumPy, and SQL.",
            "Constructed interactive data visualization dashboards using Matplotlib, Seaborn, and Tableau for executive decision-making.",
            "Implemented robust feature selection, dimensionality reduction (PCA), and hyperparameter tuning pipelines.",
            "Collaborated with data engineering teams to operationalize model scoring pipelines on AWS and Databricks."
        ]
    },
    "Web Developer": {
        "titles": ["Full Stack Web Developer", "Frontend Engineer", "Backend Developer", "Senior React/Node Developer"],
        "core_skills": [
            "HTML5", "CSS3", "JavaScript", "TypeScript", "React.js", "Next.js", "Vue.js", "Node.js",
            "Express.js", "REST API", "GraphQL", "MongoDB", "PostgreSQL", "MySQL", "Tailwind CSS",
            "Bootstrap", "Redux", "Webpack", "Vite", "Git", "GitHub", "Responsive Design",
            "WebSockets", "Prisma", "Docker", "Jest", "CI/CD", "Authentication", "JWT"
        ],
        "project_templates": [
            "E-Commerce Web Application: Developed full-stack e-commerce platform using React, Node.js, Express, and MongoDB with Stripe payment integration and JWT auth.",
            "Real-time Collaboration Board: Built responsive whiteboard app with WebSockets, Next.js, and Tailwind CSS supporting 500+ concurrent active users.",
            "SaaS Analytics Dashboard: Designed scalable frontend with TypeScript, React, and Redux Toolkit, consuming RESTful APIs with optimized lazy loading.",
            "Content Management System: Engineered headless CMS backend with Node.js, PostgreSQL, and Prisma ORM, featuring role-based access control."
        ],
        "experience_bullets": [
            "Architected and deployed responsive, user-friendly web applications using React, TypeScript, and modern CSS frameworks.",
            "Built secure RESTful APIs and microservices in Node.js and Express with comprehensive unit testing using Jest.",
            "Managed relational and NoSQL databases including PostgreSQL and MongoDB, optimizing query performance and indexing.",
            "Implemented state management architectures using Redux Toolkit and React Context for seamless user workflows.",
            "Configured Webpack, Vite, and GitHub Actions CI/CD pipelines for automated frontend and backend deployments."
        ]
    },
    "Machine Learning Engineer": {
        "titles": ["Machine Learning Engineer", "MLOps Engineer", "Senior AI Engineer", "Deep Learning Research Engineer"],
        "core_skills": [
            "Python", "TensorFlow", "PyTorch", "Keras", "Scikit-learn", "Deep Learning", "Convolutional Neural Networks",
            "Transformers", "HuggingFace", "Computer Vision", "NLP", "MLOps", "Docker", "Kubernetes",
            "FastAPI", "REST API", "CI/CD", "AWS SageMaker", "GCP Vertex AI", "Model Deployment",
            "ONNX", "Triton", "Model Monitoring", "Data Pipelines", "Ray", "Distributed Training", "Git"
        ],
        "project_templates": [
            "Autonomous Defect Detection: Trained CNN and Vision Transformer models using PyTorch, achieving 98.4% precision in manufacturing line defect identification.",
            "Production LLM Serving Pipeline: Deployed quantized HuggingFace models using FastAPI and Docker on Kubernetes with automated Prometheus latency tracking.",
            "MLOps Automation Workflow: Built automated CI/CD retraining pipeline using GitHub Actions, MLflow, and AWS SageMaker with drift detection alerts.",
            "Real-Time Recommendation System: Implemented deep collaborative filtering neural network handling 10k requests/sec with Redis feature store."
        ],
        "experience_bullets": [
            "Designed, trained, and fine-tuned deep learning architectures in PyTorch and TensorFlow for computer vision and NLP domains.",
            "Engineered production MLOps pipelines covering model versioning, experiment tracking (MLflow), and automated deployment on Kubernetes.",
            "Containerized ML inference services using Docker and FastAPI, reducing P99 latency by 35% through ONNX runtime optimizations.",
            "Implemented continuous model monitoring for data drift, concept drift, and performance degradation in production.",
            "Collaborated with data engineers to build scalable feature engineering pipelines and distributed training jobs."
        ]
    },
    "Android Developer": {
        "titles": ["Android Developer", "Mobile Application Engineer", "Senior Android Engineer", "Kotlin App Developer"],
        "core_skills": [
            "Kotlin", "Java", "Android Studio", "Android SDK", "Jetpack Compose", "XML", "MVVM", "MVI",
            "Clean Architecture", "Coroutines", "Flow", "Retrofit", "Room Database", "SQLite", "Firebase",
            "Dagger Hilt", "Koin", "REST API", "JSON", "Material Design", "Glide", "Coil", "Unit Testing",
            "JUnit", "Mockk", "ProGuard", "Google Play Console", "Git", "WorkManager", "Push Notifications"
        ],
        "project_templates": [
            "Fintech Mobile Banking App: Built modern Android app using Kotlin, Jetpack Compose, MVVM architecture, and Room database with biometrics security.",
            "Health & Fitness Tracker: Developed offline-first fitness logging app with Coroutines, Flow, WorkManager, and Google Fit SDK integration.",
            "Social Media Mobile Client: Created high-performance media feed with Retrofit, Coil, and Dagger Hilt dependency injection, maintaining 60 FPS scrolling.",
            "Smart Home IoT App: Implemented BLE connectivity and Firebase real-time notifications in Kotlin with clean architectural separation."
        ],
        "experience_bullets": [
            "Developed native Android applications using Kotlin and Jetpack Compose following MVVM and Clean Architecture patterns.",
            "Integrated RESTful web services and JSON payloads using Retrofit, OkHttp, and Kotlinx Serialization.",
            "Implemented offline data synchronization and caching using Room Database, SQLite, and Kotlin Coroutines/Flow.",
            "Optimized memory allocations, app startup times, and battery consumption using Android Studio Profiler.",
            "Published and maintained multiple apps on Google Play Store, managing release tracks and crash analytics."
        ]
    },
    "Data Analyst": {
        "titles": ["Senior Data Analyst", "Data Analyst", "Business Intelligence Analyst", "Reporting & BI Specialist"],
        "core_skills": [
            "SQL", "Excel", "Power BI", "Tableau", "Python", "Pandas", "Data Cleaning", "Data Visualization",
            "DAX", "Power Query", "Pivot Tables", "VLOOKUP", "Google Sheets", "ETL", "Snowflake", "BigQuery",
            "KPI Dashboards", "Statistical Analysis", "A/B Testing", "Data Modeling", "Alteryx", "Reporting",
            "Trend Analysis", "Business Intelligence", "Stakeholder Communication"
        ],
        "project_templates": [
            "Executive KPI BI Dashboard: Designed end-to-end Power BI report connected to Snowflake via DirectQuery, tracking $50M+ revenue across 8 regions.",
            "Customer Segmentation Analysis: Cleaned and normalized 500k customer records in SQL and Pandas, identifying high-value behavioral cohorts.",
            "Marketing Campaign ROI Tracker: Automated weekly reporting workflow in Tableau and Excel, saving 15 manual hours per week for marketing leadership.",
            "Supply Chain Logistics Optimization: Analyzed fulfillment bottlenecks using SQL queries and Python visualizations, reducing delivery delays by 14%."
        ],
        "experience_bullets": [
            "Authored complex SQL queries involving multi-table joins, subqueries, and window functions to extract actionable business insights.",
            "Developed interactive, automated Power BI and Tableau dashboards for senior leadership and operational teams.",
            "Conducted descriptive statistics, trend analysis, and cohort studies using Python (Pandas) and advanced Excel functions.",
            "Transformed unstructured data through ETL pipelines using Power Query and Alteryx to ensure data integrity and hygiene.",
            "Presented analytical findings and KPI recommendations directly to executive stakeholders."
        ]
    },
    "DevOps Engineer": {
        "titles": ["DevOps Engineer", "Cloud Infrastructure Engineer", "Site Reliability Engineer (SRE)", "Platform Engineer"],
        "core_skills": [
            "Docker", "Kubernetes", "AWS", "Azure", "GCP", "Terraform", "Ansible", "CI/CD", "Jenkins",
            "GitHub Actions", "GitLab CI", "Linux", "Bash", "Shell Scripting", "Python", "Prometheus",
            "Grafana", "ELK Stack", "Infrastructure as Code", "Helm", "ArgoCD", "Nginx", "Terraform Cloud",
            "Security", "IAM", "Networking", "SRE", "DevSecOps"
        ],
        "project_templates": [
            "Multi-Cluster Kubernetes Architecture: Provisioned EKS clusters on AWS using Terraform and Helm charts, implementing automated GitOps with ArgoCD.",
            "Enterprise CI/CD Modernization: Replaced legacy build systems with GitHub Actions and Jenkins pipelines, reducing deployment cycle times by 65%.",
            "Observability & Alerting Platform: Deployed Prometheus, Grafana, and Alertmanager across 100+ microservices with automated Slack escalation policies.",
            "Zero-Downtime Migration: Led seamless cloud infrastructure migration from on-premise servers to AWS utilizing Terraform and Ansible playbooks."
        ],
        "experience_bullets": [
            "Designed and maintained resilient, scalable cloud infrastructure on AWS and Azure using Terraform (Infrastructure as Code).",
            "Orchestrated containerized microservices using Docker and Kubernetes, configuring ingress controllers, HPA, and service meshes.",
            "Built robust CI/CD deployment pipelines incorporating static code analysis, vulnerability scanning, and automated integration tests.",
            "Implemented centralized logging and monitoring solutions using Prometheus, Grafana, and the ELK stack.",
            "Administered Linux server environments, automating system administration tasks via Bash and Python scripts."
        ]
    },
    "Java Developer": {
        "titles": ["Java Software Engineer", "Senior Backend Java Developer", "Spring Boot Microservices Engineer", "Java Enterprise Developer"],
        "core_skills": [
            "Java", "Spring Boot", "Spring MVC", "Spring Cloud", "Hibernate", "JPA", "Microservices", "REST API",
            "Maven", "Gradle", "SQL", "PostgreSQL", "MySQL", "Oracle", "Kafka", "RabbitMQ", "Redis",
            "Docker", "Kubernetes", "JUnit", "Mockito", "Design Patterns", "Multithreading", "OOP",
            "Git", "Jenkins", "Web Services", "JSON", "Agile", "Linux"
        ],
        "project_templates": [
            "Banking Core Transaction Engine: Engineered high-throughput microservices using Spring Boot, Kafka, and PostgreSQL processing 5,000 TPS with ACID compliance.",
            "Enterprise Inventory Microservices: Built RESTful API ecosystem with Spring Cloud Eureka, Feign, and Redis distributed caching.",
            "Legacy Monolith Modernization: Refactored legacy monolithic Java EE application into 8 independent Spring Boot microservices with Dockerized deployments.",
            "Payment Gateway Integration Service: Developed secure backend payment module with Hibernate ORM, JUnit/Mockito testing, and resilient circuit breakers (Resilience4j)."
        ],
        "experience_bullets": [
            "Architected and developed enterprise-grade backend services and microservices using Java 17 and Spring Boot framework.",
            "Designed relational database schemas and optimized JPA/Hibernate object-relational mapping queries.",
            "Integrated distributed messaging systems using Apache Kafka and RabbitMQ for asynchronous event-driven communication.",
            "Wrote comprehensive unit and integration test suites utilizing JUnit 5 and Mockito, maintaining 85%+ test coverage.",
            "Applied object-oriented principles, Clean Architecture, and software design patterns (Factory, Singleton, Observer)."
        ]
    },
    "Business Analyst": {
        "titles": ["Senior Business Analyst", "IT Business Systems Analyst", "Product Business Analyst", "Agile Business Analyst"],
        "core_skills": [
            "Requirements Gathering", "Business Process Modeling", "BPMN", "UML", "Use Cases", "User Stories",
            "Stakeholder Management", "Agile", "Scrum", "JIRA", "Confluence", "SQL", "Excel", "Power BI",
            "Tableau", "Gap Analysis", "SWOT Analysis", "UAT", "BRD", "FRD", "Wireframing", "Visio",
            "Process Improvement", "Product Backlog", "Data Analysis", "Functional Specifications"
        ],
        "project_templates": [
            "Digital Banking Platform Overhaul: Gathered requirements from 15+ global stakeholders, producing BRDs, user stories, and acceptance criteria in JIRA for 4 sprint teams.",
            "Supply Chain Process Re-engineering: Mapped As-Is and To-Be workflows using BPMN in Visio, uncovering inefficiencies and saving $1.2M annually.",
            "Enterprise CRM Implementation: Led end-to-end User Acceptance Testing (UAT) across 200+ business users with 99% test case resolution prior to go-live.",
            "Customer Retention Analytics: Conducted data analysis in SQL and Excel to define KPI dashboards, aligning business and technical deliverables."
        ],
        "experience_bullets": [
            "Facilitated stakeholder workshops, interviews, and JAD sessions to elicit, document, and prioritize business and functional requirements.",
            "Authored comprehensive Business Requirement Documents (BRD), Functional Requirement Documents (FRD), and detailed JIRA user stories.",
            "Modeled complex business processes and system workflows using BPMN 2.0, Lucidchart, and Microsoft Visio.",
            "Orchestrated User Acceptance Testing (UAT) cycles, defining test scenarios, tracking defect resolution, and securing sign-offs.",
            "Bridged communication between executive business leaders, product managers, and engineering development teams."
        ]
    },
    "Network Engineer": {
        "titles": ["Network Engineer", "Senior Network Administrator", "Network Security Engineer", "Infrastructure & Network Specialist"],
        "core_skills": [
            "Networking", "Cisco", "CCNA", "CCNP", "Routing", "Switching", "TCP/IP", "Firewall", "VPN",
            "LAN", "WAN", "VLAN", "BGP", "OSPF", "EIGRP", "Network Security", "Wireshark", "DNS",
            "DHCP", "Subnetting", "Palo Alto", "Fortinet", "IPSec", "SD-WAN", "Network Monitoring",
            "Troubleshooting", "Python", "Ansible", "Load Balancer", "F5", "MPLS"
        ],
        "project_templates": [
            "Campus Enterprise Network Redesign: Upgraded campus-wide network infrastructure across 12 buildings using Cisco Catalyst switches and redundant BGP/OSPF routing.",
            "Next-Gen Firewall Deployment: Implemented Palo Alto Networks and Fortinet firewalls with IPSec VPN tunnels for 20+ branch office locations.",
            "Global SD-WAN Implementation: Successfully rolled out Cisco SD-WAN across 45 remote sites, cutting WAN circuit operational costs by 35%.",
            "Network Automation Framework: Built Python scripts utilizing Netmiko and Ansible to automate switch configuration backups and VLAN provisioning."
        ],
        "experience_bullets": [
            "Configured, maintained, and troubleshot enterprise routing and switching infrastructure using Cisco, Juniper, and Arista platforms.",
            "Administered network security appliances including Palo Alto, Fortinet firewalls, and Site-to-Site IPSec / SSL VPNs.",
            "Conducted packet-level analysis and deep network troubleshooting using Wireshark and SNMP monitoring tools.",
            "Managed core network services including DNS, DHCP, NTP, IPAM, and multi-VLAN segmentation.",
            "Developed network automation workflows using Python, Netmiko, and Ansible to streamline routine configuration tasks."
        ]
    },
    "HR Recruiter": {
        "titles": ["Senior Talent Acquisition Specialist", "Technical Recruiter", "HR Recruiter", "People Operations & Recruiting Partner"],
        "core_skills": [
            "Recruitment", "Talent Acquisition", "Technical Sourcing", "Interviewing", "Onboarding", "HRMS",
            "Applicant Tracking System", "ATS", "Greenhouse", "Lever", "Workday", "LinkedIn Recruiter",
            "Boolean Search", "Screening", "Candidate Assessment", "Employee Relations", "Job Descriptions",
            "Salary Negotiation", "Offer Management", "Employer Branding", "HR Policies", "Labor Law Compliance",
            "Payroll", "Performance Management", "Talent Pipeline"
        ],
        "project_templates": [
            "Hypergrowth Engineering Hiring: Sourced, screened, and hired 45+ software and data engineers in 6 months using LinkedIn Recruiter and Greenhouse ATS.",
            "Global Onboarding Experience Revamp: Redesigned onboarding workflows in Workday, increasing new-hire satisfaction scores from 78% to 95%.",
            "Diversity & Inclusion Sourcing Initiative: Built specialized talent pipelines with targeted Boolean search techniques, improving candidate diversity by 40%.",
            "Campus Recruitment Campaign: Managed end-to-end university recruiting drives across 10 universities, recruiting 30 top-tier graduate trainees."
        ],
        "experience_bullets": [
            "Managed full-cycle recruitment processes from requisition intake and candidate sourcing through offer negotiation and onboarding.",
            "Utilized LinkedIn Recruiter, GitHub, and advanced Boolean search queries to identify high-caliber passive technical talent.",
            "Conducted competency-based behavioral screening interviews and coordinated multi-stage technical evaluations.",
            "Administered modern Applicant Tracking Systems (Greenhouse, Lever, Workday) ensuring pipeline velocity and compliance.",
            "Partnered with hiring managers and department leaders to understand workforce planning requirements and compensation benchmarks."
        ]
    },
    "Marketing Manager": {
        "titles": ["Marketing Manager", "Digital Marketing Manager", "Brand Marketing Lead", "Growth Marketing Manager"],
        "core_skills": [
            "Marketing Strategy", "Digital Marketing", "SEO", "SEM", "Content Marketing", "Social Media Marketing",
            "Brand Management", "Market Research", "Google Analytics", "Google Ads", "Facebook Ads",
            "Email Marketing", "Campaign Management", "Marketing Automation", "HubSpot", "CRM",
            "Product Marketing", "Competitor Analysis", "Budget Management", "Public Relations",
            "Copywriting", "Influencer Marketing", "Growth Marketing", "A/B Testing", "KPI Tracking"
        ],
        "project_templates": [
            "Brand Relaunch Campaign: Led end-to-end rebranding across digital and print channels, growing organic traffic by 62% within two quarters.",
            "Performance Marketing Overhaul: Restructured Google Ads and Facebook Ads campaigns using A/B testing, cutting customer acquisition cost by 28%.",
            "Content & SEO Growth Engine: Built a content calendar and SEO strategy that took the company blog from 5k to 80k monthly organic visitors.",
            "Product Launch GTM Strategy: Coordinated cross-functional go-to-market plan for a new product line, hitting sales targets in the first quarter."
        ],
        "experience_bullets": [
            "Developed and executed integrated marketing strategies across SEO, SEM, email, and social channels to drive qualified leads.",
            "Managed marketing budgets and vendor relationships, optimizing spend allocation across paid and organic channels using Google Analytics.",
            "Led a cross-functional team through product marketing launches, aligning messaging with sales and product stakeholders.",
            "Built marketing automation workflows in HubSpot to nurture leads and improve conversion rates across the funnel.",
            "Analyzed campaign KPIs and ROI, presenting data-driven recommendations to senior leadership."
        ]
    },
    "Financial Analyst": {
        "titles": ["Financial Analyst", "Senior Financial Analyst", "Corporate Finance Analyst", "FP&A Analyst"],
        "core_skills": [
            "Financial Modeling", "Financial Analysis", "Excel", "Valuation", "Forecasting", "Budgeting",
            "Variance Analysis", "Financial Statements", "Accounting", "GAAP", "IFRS", "Risk Analysis",
            "Investment Analysis", "Equity Research", "DCF", "Ratio Analysis", "SQL", "Power BI",
            "Tableau", "VBA", "Financial Reporting", "Cost Analysis", "Capital Budgeting", "Cash Flow Analysis"
        ],
        "project_templates": [
            "Annual Budget & Forecast Model: Built a 3-statement financial model in Excel/VBA used for company-wide budgeting across 6 business units.",
            "M&A Valuation Analysis: Performed DCF and comparable company analysis to support a $40M acquisition decision.",
            "Cost Optimization Initiative: Conducted variance analysis across departments, identifying $1.5M in annual cost savings.",
            "Investor Reporting Dashboard: Built a Power BI dashboard automating monthly financial reporting for the executive team."
        ],
        "experience_bullets": [
            "Built and maintained detailed financial models for budgeting, forecasting, and scenario planning.",
            "Prepared monthly financial statements and variance analysis reports in accordance with GAAP standards.",
            "Conducted valuation analysis, including DCF and comparable company analysis, to support investment decisions.",
            "Automated recurring financial reporting workflows using Excel VBA and Power BI, reducing close time by 30%.",
            "Partnered with department heads to track budget performance and recommend corrective actions."
        ]
    },
    "Mechanical Engineer": {
        "titles": ["Mechanical Engineer", "Design Engineer", "Manufacturing Engineer", "Product Development Engineer"],
        "core_skills": [
            "AutoCAD", "SolidWorks", "CATIA", "ANSYS", "Creo", "CAD", "CAM", "GD&T", "Thermodynamics",
            "Fluid Mechanics", "Machine Design", "Manufacturing Processes", "CNC Machining",
            "Finite Element Analysis", "HVAC", "Product Design", "Prototyping", "Quality Control",
            "Six Sigma", "Lean Manufacturing", "Material Science", "Mechanical Design", "Robotics", "3D Printing"
        ],
        "project_templates": [
            "Automated Assembly Line Redesign: Redesigned a production line layout using Lean Manufacturing principles, increasing throughput by 22%.",
            "Structural Component FEA Analysis: Performed finite element analysis in ANSYS on a load-bearing bracket, reducing material usage by 15% while meeting safety factors.",
            "New Product Prototype Development: Designed and 3D-printed functional prototypes in SolidWorks for a consumer hardware product, cutting design iteration time by 40%.",
            "HVAC System Optimization: Modeled airflow and thermal performance for a commercial HVAC system, improving energy efficiency by 18%."
        ],
        "experience_bullets": [
            "Designed mechanical components and assemblies using SolidWorks and AutoCAD, ensuring compliance with GD&T standards.",
            "Performed finite element analysis (FEA) and thermal simulations to validate design integrity before production.",
            "Collaborated with manufacturing teams to optimize CNC machining processes and reduce production costs.",
            "Led Six Sigma and Lean Manufacturing initiatives to improve production line efficiency and reduce defects.",
            "Developed and tested prototypes, iterating on designs based on quality control and performance test results."
        ]
    },
    "Civil Engineer": {
        "titles": ["Civil Engineer", "Structural Engineer", "Site Engineer", "Construction Project Engineer"],
        "core_skills": [
            "AutoCAD", "STAAD Pro", "Revit", "Structural Analysis", "Construction Management", "Surveying",
            "Site Supervision", "Concrete Technology", "Estimation and Costing", "Building Codes",
            "Project Planning", "Primavera", "MS Project", "Geotechnical Engineering", "Quantity Surveying",
            "Structural Design", "Civil 3D", "ETABS", "Highway Engineering", "Safety Compliance"
        ],
        "project_templates": [
            "Residential Complex Structural Design: Designed structural systems for a 12-storey residential complex using ETABS and STAAD Pro, ensuring compliance with local building codes.",
            "Highway Widening Project: Supervised site execution for a 5 km highway widening project, coordinating surveying, estimation, and contractor management.",
            "Commercial Building Cost Estimation: Prepared detailed quantity surveying and cost estimates for a commercial building project using AutoCAD and Excel.",
            "Site Safety & Quality Program: Implemented a site safety compliance program across 3 active construction sites, reducing incident rates by 35%."
        ],
        "experience_bullets": [
            "Prepared structural designs and drawings using AutoCAD, Revit, and STAAD Pro in compliance with building codes.",
            "Supervised on-site construction activities, coordinating with contractors, surveyors, and quality inspectors.",
            "Conducted quantity surveying and cost estimation for materials and labor across multiple project phases.",
            "Managed project schedules and resource allocation using Primavera and MS Project.",
            "Ensured adherence to safety compliance standards and geotechnical requirements throughout construction."
        ]
    },
    "Sales Executive": {
        "titles": ["Sales Executive", "Business Development Executive", "Account Executive", "Regional Sales Manager"],
        "core_skills": [
            "Sales Strategy", "Lead Generation", "Cold Calling", "Negotiation", "CRM", "Salesforce",
            "Account Management", "B2B Sales", "B2C Sales", "Client Relationship Management",
            "Sales Forecasting", "Pipeline Management", "Closing Deals", "Upselling", "Cross-selling",
            "Territory Management", "Sales Presentations", "Market Analysis", "Target Achievement", "Networking"
        ],
        "project_templates": [
            "Enterprise Account Expansion: Grew a key enterprise account from $200k to $750k in annual revenue through strategic upselling and relationship management.",
            "New Territory Launch: Built a sales pipeline from scratch in a new territory, closing 25 new B2B accounts within the first year using Salesforce CRM.",
            "Sales Process Optimization: Redesigned the lead qualification and follow-up process, improving conversion rate from lead to closed deal by 20%.",
            "Channel Partner Program: Developed a channel partner network that contributed 30% of total quarterly sales."
        ],
        "experience_bullets": [
            "Achieved and consistently exceeded quarterly sales targets through proactive lead generation and pipeline management.",
            "Built and maintained strong client relationships, managing accounts through the full sales cycle using Salesforce CRM.",
            "Conducted sales presentations and negotiations with prospective B2B clients, closing high-value deals.",
            "Analyzed market trends and competitor activity to refine territory sales strategy.",
            "Collaborated with marketing teams to align campaigns with sales targets and improve lead quality."
        ]
    },
    "Content Writer": {
        "titles": ["Content Writer", "Senior Content Writer", "SEO Content Specialist", "Copywriter"],
        "core_skills": [
            "Content Writing", "Copywriting", "SEO Writing", "Blogging", "Editing", "Proofreading",
            "Content Strategy", "Creative Writing", "Technical Writing", "WordPress", "Grammar",
            "Storytelling", "Social Media Content", "Keyword Research", "Content Management Systems",
            "Research Skills", "Ghostwriting", "Script Writing", "Email Copywriting", "Brand Voice"
        ],
        "project_templates": [
            "SEO Blog Content Program: Wrote and optimized 100+ SEO-driven blog articles, growing organic search traffic by 45% over six months.",
            "Brand Voice Guide & Website Copy: Developed a brand voice guide and rewrote core website copy, improving on-page conversion rate by 18%.",
            "Email Nurture Sequence: Wrote a 10-part email nurture sequence for a SaaS product, increasing trial-to-paid conversion by 12%.",
            "Technical Documentation Overhaul: Rewrote product documentation and help-center articles for clarity, reducing support tickets by 20%."
        ],
        "experience_bullets": [
            "Researched and wrote SEO-optimized blog posts, articles, and landing pages aligned with target keyword strategy.",
            "Collaborated with marketing and design teams to produce content calendars and maintain consistent brand voice.",
            "Edited and proofread content across multiple channels, ensuring grammatical accuracy and readability.",
            "Managed content publishing workflows using WordPress and other content management systems.",
            "Conducted keyword research and competitor content analysis to inform content strategy."
        ]
    },
    "Staff Nurse": {
        "summary_tail": "Committed to safe, compassionate patient care and strict infection control, with experience working across wards and emergency teams.",
        "titles": ["Staff Nurse", "Registered Nurse", "ICU Staff Nurse", "Clinical Nurse"],
        "tools_line": "Tools & Methodologies: Electronic Medical Records, Infection Control Protocols, SBAR Handover, Bedside Monitoring",
        "core_skills": [
            "Patient Care", "Vital Signs Monitoring", "IV Cannulation", "Medication Administration", "Wound Dressing",
            "Basic Life Support", "ACLS", "ICU Nursing", "Infection Control", "Electronic Medical Records",
            "Catheterization", "Patient Assessment", "Care Plans", "Emergency Nursing", "Triage",
            "Ventilator Care", "Sterile Technique", "Patient Education", "Phlebotomy", "Post-operative Care",
            "Nursing Documentation", "Pediatric Nursing", "Maternal and Newborn Care", "Clinical Handover"
        ],
        "project_templates": [
            "Infection Control Audit: Led a ward-level hand hygiene and catheter-care audit, lowering reported catheter-associated infections by 28% over two quarters.",
            "Post-operative Recovery Protocol: Standardised pain assessment and early mobilisation checklists for a 30-bed surgical ward, shortening average stay by half a day.",
            "Patient Education Drive: Designed discharge teaching sheets on diabetic foot care and medication timing, improving follow-up attendance.",
            "Emergency Response Training: Conducted Basic Life Support refreshers for 40 nursing staff and tracked mock-code response times."
        ],
        "experience_bullets": [
            "Delivered direct patient care for 8-10 patients per shift, monitoring vital signs and recording observations in the electronic medical record.",
            "Administered oral, intravenous and intramuscular medication following the five rights of medication safety.",
            "Performed IV cannulation, catheterization, wound dressing and sterile procedures in line with infection control policy.",
            "Responded to emergencies using Basic Life Support and ACLS protocols and assisted the physician team during resuscitation.",
            "Prepared patients and families for discharge with clear education on medication, diet and follow-up care."
        ]
    },
    "Pharmacist": {
        "summary_tail": "Focused on medication safety, accurate dispensing and patient counselling, with a record of regulatory compliance.",
        "titles": ["Clinical Pharmacist", "Hospital Pharmacist", "Retail Pharmacist", "Pharmacovigilance Associate"],
        "tools_line": "Tools & Methodologies: Pharmacy Management Software, Drug Interaction Databases, GxP, Inventory Control",
        "core_skills": [
            "Dispensing", "Prescription Verification", "Drug Interactions", "Pharmacology", "Clinical Pharmacy",
            "Pharmacovigilance", "Adverse Drug Reaction Reporting", "Inventory Management", "Good Pharmacy Practice",
            "Patient Counselling", "Drugs and Cosmetics Act", "Quality Assurance", "GMP", "Formulation",
            "Medication Reconciliation", "Cold Chain Handling", "Narcotics Record Keeping", "Pharmaceutical Analysis",
            "Regulatory Affairs", "Pharmacy Management Software"
        ],
        "project_templates": [
            "Medication Error Reduction: Introduced a double-check step for high-alert drugs in a 200-bed hospital pharmacy, cutting dispensing errors by 40%.",
            "Adverse Drug Reaction Register: Built a reporting workflow for ADR capture and submission to the pharmacovigilance programme.",
            "Inventory Optimisation: Reorganised expiry tracking and reorder levels, reducing expired stock write-offs by 22%.",
            "Patient Counselling Programme: Ran structured counselling sessions on inhaler technique and insulin storage for chronic-care patients."
        ],
        "experience_bullets": [
            "Verified prescriptions, checked for drug interactions and dosage errors, and dispensed medication accurately.",
            "Counselled patients on correct use, side effects and storage of prescribed medicines.",
            "Maintained narcotics and controlled-substance registers in compliance with the Drugs and Cosmetics Act.",
            "Managed pharmacy inventory, expiry tracking and cold chain storage for vaccines and insulin.",
            "Reported adverse drug reactions and supported pharmacovigilance and quality audits."
        ]
    },
    "Electrical Engineer": {
        "summary_tail": "Experienced in power distribution, protection and control systems, with a focus on safe and reliable electrical installations.",
        "titles": ["Electrical Engineer", "Graduate Engineer Trainee - Electrical", "Power Systems Engineer", "Electrical Design Engineer"],
        "tools_line": "Tools & Methodologies: IEC and IS Standards, Single Line Diagrams, Load Calculations, Safety Permits",
        "core_skills": [
            "Power Systems", "AutoCAD Electrical", "ETAP", "MATLAB", "Switchgear", "Transformers", "Protection Relays",
            "Load Flow Analysis", "Short Circuit Analysis", "Electrical Machines", "Motor Control", "PLC", "SCADA",
            "Earthing Design", "Cable Sizing", "Single Line Diagrams", "Substation Maintenance", "Power Electronics",
            "Renewable Energy", "Solar PV Design", "Energy Audit", "Testing and Commissioning", "HT/LT Panels"
        ],
        "project_templates": [
            "Substation Load Study: Modelled a 33/11 kV substation in ETAP and recommended transformer re-balancing that reduced peak loading by 14%.",
            "Rooftop Solar Design: Designed a 250 kWp rooftop solar PV system including string sizing, cable selection and protection scheme.",
            "Motor Control Panel Retrofit: Replaced relay logic with PLC-based control for a conveyor line, cutting downtime by 20%.",
            "Energy Audit: Conducted a plant energy audit and identified power-factor correction savings of 9% on monthly bills."
        ],
        "experience_bullets": [
            "Prepared single line diagrams, load calculations and cable schedules using AutoCAD Electrical and ETAP.",
            "Supervised installation, testing and commissioning of HT/LT panels, transformers and switchgear.",
            "Carried out short circuit and load flow analysis and set protection relay coordination.",
            "Maintained substation equipment and followed permit-to-work and electrical safety procedures.",
            "Programmed and troubleshot PLC and SCADA systems for industrial motor control."
        ]
    },
    "Electronics Engineer": {
        "summary_tail": "Experienced in embedded firmware, circuit design and hardware bring-up, from schematic to tested prototype.",
        "titles": ["Electronics Engineer", "Embedded Systems Engineer", "VLSI Design Engineer", "Hardware Design Engineer"],
        "tools_line": "Tools & Methodologies: Oscilloscope, Logic Analyzer, Schematic Review, Design for Test, Lab Debugging",
        "core_skills": [
            "Embedded C", "Microcontrollers", "ARM Cortex", "Arduino", "Raspberry Pi", "PCB Design", "Altium Designer",
            "Verilog", "VHDL", "FPGA", "Analog Circuit Design", "Digital Electronics", "Signal Processing",
            "RTOS", "I2C", "SPI", "UART", "Oscilloscope", "Sensors and Actuators", "IoT", "Circuit Simulation",
            "Cadence", "Wireless Communication", "Firmware Development"
        ],
        "project_templates": [
            "Smart Energy Meter: Built an IoT energy meter on an ARM Cortex-M board with I2C sensors and MQTT reporting to a dashboard.",
            "FPGA Image Filter: Implemented a real-time convolution filter in Verilog on an FPGA, meeting timing at 100 MHz.",
            "Four-Layer PCB Design: Designed and bring-up tested a four-layer sensor board in Altium Designer, resolving signal integrity issues found on the oscilloscope.",
            "RTOS Motor Controller: Wrote FreeRTOS firmware for a BLDC motor driver with UART diagnostics."
        ],
        "experience_bullets": [
            "Developed embedded C firmware for ARM Cortex microcontrollers using I2C, SPI and UART peripherals.",
            "Designed schematics and PCB layouts in Altium Designer and supported board bring-up in the lab.",
            "Wrote and verified RTL in Verilog and VHDL and validated designs on FPGA boards.",
            "Debugged hardware and firmware issues using oscilloscopes, logic analyzers and JTAG debuggers.",
            "Integrated sensors and wireless modules for IoT prototypes and documented test results."
        ]
    }
}

FIRST_NAMES = ["Alex", "Jordan", "Taylor", "Morgan", "Sam", "Chris", "Pat", "Devin", "Casey", "Avery",
               "Priya", "Rahul", "Ananya", "Rohan", "Sneha", "Vikram", "Neha", "Arjun", "Aditi", "Karan",
               "David", "Sarah", "Michael", "Emily", "James", "Jessica", "Daniel", "Laura", "Robert", "Sophia"]
LAST_NAMES = ["Patel", "Sharma", "Verma", "Kumar", "Singh", "Gupta", "Deshmukh", "Reddy", "Nair", "Mehta",
              "Smith", "Johnson", "Williams", "Brown", "Jones", "Miller", "Davis", "Wilson", "Anderson", "Taylor"]
UNIVERSITIES = [
    "University of California, Berkeley", "University of Texas at Austin", "Georgia Institute of Technology",
    "Carnegie Mellon University", "University of Washington", "Purdue University", "IIT Bombay", "IIT Delhi",
    "BITS Pilani", "National University of Singapore", "University of Illinois Urbana-Champaign", "NYU"
]
DEGREES = [
    "B.S. in Computer Science", "B.Tech in Information Technology", "M.S. in Data Science",
    "B.S. in Software Engineering", "M.S. in Computer Engineering", "B.A. in Business Administration",
    "M.B.A. in Human Resources", "B.S. in Electrical and Computer Engineering"
]

CATEGORY_DEGREES = {
    "Staff Nurse": ["B.Sc. Nursing", "GNM Diploma in Nursing", "Post Basic B.Sc. Nursing"],
    "Pharmacist": ["B.Pharm", "Pharm.D", "M.Pharm in Pharmacology"],
    "Electrical Engineer": ["B.Tech in Electrical Engineering", "B.E. in Electrical and Electronics Engineering", "M.Tech in Power Systems"],
    "Electronics Engineer": ["B.Tech in Electronics and Communication Engineering", "B.E. in Electronics Engineering", "M.Tech in VLSI Design"],
}
CATEGORY_INSTITUTES = {
    "Staff Nurse": ["Christian Medical College, Vellore", "Manipal College of Nursing", "AIIMS College of Nursing", "Rajiv Gandhi University of Health Sciences"],
    "Pharmacist": ["Manipal College of Pharmaceutical Sciences", "JSS College of Pharmacy", "Jamia Hamdard", "BITS Pilani"],
    "Electrical Engineer": ["NIT Trichy", "VIT Vellore", "IIT Madras", "College of Engineering Pune"],
    "Electronics Engineer": ["NIT Surathkal", "VIT Vellore", "IIT Hyderabad", "PSG College of Technology"],
}
CATEGORY_CERTS = {
    "Staff Nurse": "Basic Life Support (BLS) Certification - Indian Resuscitation Council (2022)",
    "Pharmacist": "Registered Pharmacist - State Pharmacy Council (2021)",
}


def generate_resume(category: str, candidate_id: int) -> dict:
    cat_data = CATEGORIES[category]
    first = random.choice(FIRST_NAMES)
    last = random.choice(LAST_NAMES)
    name = f"{first} {last}"
    email = f"{first.lower()}.{last.lower()}{random.randint(10, 99)}@gmail.com"
    phone = f"+1 ({random.randint(200, 999)}) {random.randint(200, 999)}-{random.randint(1000, 9999)}"
    linkedin = f"linkedin.com/in/{first.lower()}-{last.lower()}-{random.randint(100, 999)}"
    github = f"github.com/{first.lower()}{last.lower()}"
    
    title = random.choice(cat_data["titles"])
    degree = random.choice(CATEGORY_DEGREES.get(category, DEGREES))
    uni = random.choice(CATEGORY_INSTITUTES.get(category, UNIVERSITIES))
    grad_year = random.randint(2015, 2024)
    exp_years = 2026 - grad_year
    
    # Sample 10-18 skills
    sampled_skills = random.sample(cat_data["core_skills"], k=random.randint(10, min(18, len(cat_data["core_skills"]))))
    
    # 2-3 projects
    sampled_projects = random.sample(cat_data["project_templates"], k=random.randint(2, len(cat_data["project_templates"])))
    
    # 3-4 experience bullets
    sampled_bullets = random.sample(cat_data["experience_bullets"], k=random.randint(3, len(cat_data["experience_bullets"])))
    
    # Compose structured resume text
    text_lines = [
        f"{name}",
        f"{title} | {email} | {phone} | {linkedin} | {github}",
        "",
        "PROFESSIONAL SUMMARY",
        f"Results-driven and certified {title} with {exp_years}+ years of experience specializing in {', '.join(sampled_skills[:4])}. {cat_data.get('summary_tail', 'Proven track record in designing, building, and optimizing scalable systems and high-impact domain solutions. Adept in cross-functional collaboration and delivering measurable business outcomes.')}",
        "",
        "TECHNICAL SKILLS & COMPETENCIES",
        f"Core Proficiencies: {', '.join(sampled_skills)}",
        cat_data.get("tools_line", "Tools & Methodologies: Git, Agile, Scrum, CI/CD, JIRA, REST API, Problem Solving"),
        "",
        "PROFESSIONAL EXPERIENCE",
        f"Senior Specialist / {title} - Enterprise Tech Corp (2020 - Present)",
    ]
    for bullet in sampled_bullets:
        text_lines.append(f"• {bullet}")
        
    text_lines.extend([
        "",
        f"Associate {title} - Global Innovations Inc (2018 - 2020)",
        f"• Contributed to core feature delivery using {random.choice(sampled_skills)} and {random.choice(sampled_skills)}.",
        f"• Collaborated with team members to enhance code quality, automated test coverage, and documentation.",
        "",
        "KEY PROJECTS",
    ])
    for proj in sampled_projects:
        text_lines.append(f"• {proj}")
        
    text_lines.extend([
        "",
        "EDUCATION & CERTIFICATIONS",
        f"{degree} - {uni}, {grad_year}",
        CATEGORY_CERTS.get(category, f"Certified Professional in {category} - Industry Accreditation Board (2022)")
    ])
    
    raw_text = "\n".join(text_lines)
    
    return {
        "filename": f"resume_{category.replace(' ', '_').lower()}_{candidate_id:03d}.pdf",
        "category": category,
        "name": name,
        "email": email,
        "title": title,
        "exp_years": exp_years,
        "raw_text": raw_text
    }

def main(output_csv="data/labeled_resumes.csv", samples_per_cat=50):
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    rows = []
    idx = 1
    for cat in CATEGORIES:
        for _ in range(samples_per_cat):
            rows.append(generate_resume(cat, idx))
            idx += 1
            
    df = pd.DataFrame(rows)
    # Shuffle
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    df.to_csv(output_csv, index=False)
    print(f"Generated {len(df)} resumes across {len(CATEGORIES)} categories into '{output_csv}'.")
    print(df["category"].value_counts())

if __name__ == "__main__":
    main()
