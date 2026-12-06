# Two-Minute Screen-Recording Demo Script

*(Target duration: ~2 minutes | Clear, non-technical language suitable for an internship walkthrough)*

---

**[0:00 – 0:20] The Problem & Solution**
"Hi, I'm demonstrating my **Research Brief Generator**. Standard AI tools often generate fluent market reports from memory—sometimes inventing statistics or mixing outdated numbers without clear sources. I built this application to solve that: it produces a crisp, one-page executive research brief where **every single number is verified against an actual source passage and linked to a clickable citation**."

**[0:20 – 0:40] User Input & Knowledge Base**
"On the left panel, the user doesn't have to upload documents for every query. The app already indexes ten World Bank and IMF PDF reports—nearly a thousand pages covering India's economy, banking sector, trade, and global prospects. The user simply enters a topic—like *Indian Banking and Financial Sector*—along with the geography, timeframe, and areas to cover, and clicks **Generate Research Brief**."

**[0:40 – 1:05] Research & Hybrid RAG Retrieval**
"As the workflow runs, you can see genuine progress stages on the left. First, Groq breaks the topic into focused research questions. Next, it discovers recent authoritative sources on the web using Groq Compound web search—such as central bank and regulatory updates—and extracts readable text from those pages. Both the uploaded PDFs and the new web sources are searched together using **Hybrid RAG**, combining keyword matching for exact numbers with semantic meaning search."

**[1:05 – 1:35] Structured Extraction & Python Verification**
"Instead of letting the AI write a report directly from raw text, it first extracts candidate facts into structured records. Then **Python validates every single fact**: it checks that the number actually appears in the cited paragraph, verifies units and reporting periods, flags conflicting figures across reports instead of guessing, and performs any growth calculations itself in Python."

**[1:35 – 2:00] One-Page Brief, Clickable Citations & PDF Export**
"Here is the final output: a clean, one-page research brief. Notice that every metric and bullet has clickable citations like `[1]` and `[2]`. Clicking a citation opens the exact World Bank PDF at that page number or launches the original website. Users can also inspect the **Source Register** and **Evidence Register** tabs to audit every supporting passage, or click **Export 1-Page PDF** to download a print-ready brief with all clickable citations preserved. Thank you!"
