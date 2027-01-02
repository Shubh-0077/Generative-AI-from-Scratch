"""
RunnableBranch Primitive
- Implements conditional `if / elif / else` routing inside chains.
- Evaluates `(condition_callable, runnable)` tuples in order and falls back to the
  final default Runnable when no condition matches.
- Also demonstrates LCEL pipe (`|`) shorthand alongside `RunnableBranch`.
"""

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import (
    RunnableBranch,
    RunnablePassthrough,
)
from langchain_groq import ChatGroq

load_dotenv()

prompt1 = PromptTemplate(
    template="Write a detailed report on {topic}",
    input_variables=["topic"],
)

prompt2 = PromptTemplate(
    template="Summarize the following text\n{text}",
    input_variables=["text"],
)

model = ChatGroq(model="openai/gpt-oss-120b")
parser = StrOutputParser()

# LCEL pipe syntax (`|`) is shorthand for `RunnableSequence`
report_gen_chain = prompt1 | model | parser

branch_chain = RunnableBranch(
    (lambda x: len(x.split()) > 300, prompt2 | model | parser),
    RunnablePassthrough(),
)

final_chain = report_gen_chain | branch_chain

print(final_chain.invoke({"topic": "Messi VS Ronaldo"}))


# OUTPUT :
"""
**Summary – “Lionel Messi vs. Cristiano Ronaldo: A Comprehensive Comparative Analysis” (Prepared 11 Dec 2026)**  

---

### 1. Core Finding  
Messi and Ronaldo have dominated elite football (2004‑2024) with extraordinary statistics, trophy collections, and global cultural impact. Their on‑field profiles, career paths, and off‑field personas differ enough that a single “best ever” label is insufficient; each excels in distinct dimensions.

---

### 2. Methodology  
- **Data sources:** Opta, Transfermarkt, FIFA/UEFA records, club reports, Deloitte, Brand Finance, Forbes, academic sport‑science papers, media analytics.  
- **Scope:** All senior‑team matches (league, cup, continental, international) from 2004‑2024; economic figures inflation‑adjusted to 2024 USD; qualitative weighting from sociology surveys and media metrics.  

---

### 3. Career Overview (Key Numbers)  

|                     | **Messi** | **Ronaldo** |
|---------------------|-----------|------------|
| Club debut          | Barcelona (2004) | Sporting CP (2002) |
| Major clubs         | Barcelona, PSG, Inter Miami | Man Utd, Real Madrid, Juventus, Al‑Nassr |
| International debut | Argentina (2005) | Portugal (2003) |
| Club appearances    | 931 | 1,048 |
| Club goals          | 818 | 862 |
| International caps  | 176 | 210 |
| International goals | 115 | 137 |

*Both continued to add to these totals in the 2024‑2026 seasons (Messi in MLS, Ronaldo in Saudi Arabia).*

---

### 4. Quantitative Comparison  

- **Goal‑scoring rate (club):** Messi 0.88 g/90 min; Ronaldo 0.93 g/90 min.  
- **Assists (club):** Messi 0.39 a/90 min; Ronaldo 0.24 a/90 min.  
- **Goal contributions:** Messi 1.27 (g + a)/90 min; Ronaldo 1.17 (g + a)/90 min.  
- **Specialty goals:** Messi 58 free‑kick goals, 42 headers; Ronaldo 31 free‑kick goals, 165 headers.  

**Trophies & Individual Honors**  
- Domestic league titles: Messi 10 (8 La Liga, 2 Ligue 1); Ronaldo 9 (Premier League 3, La Liga 2, Serie A 2, Saudi Pro 2).  
- Continental titles: each 5 Champions League crowns (Messi 4 UCL, 1 Super Cup; Ronaldo 5 UCL, 3 Super Cups).  
- International titles: Messi – Copa América 2021 & World Cup 2022; Ronaldo – Euro 2016 & Nations League 2019.  
- Ballon d’Or: Messi 8 (record); Ronaldo 5.  

**Economic Impact**  
- Peak market value: Messi €130 M (2017); Ronaldo €120 M (2018).  
- 2020‑2024 cumulative earnings: Messi ≈ $460 M (salary) + $210 M (endorsements); Ronaldo ≈ $530 M + $250 M.  
- Brand value (2024): Messi $1.0 B; Ronaldo $1.2 B.  
- Social‑media followers (Oct 2026): Messi ~420 M Instagram / 190 M X; Ronaldo ~520 M Instagram / 210 M X.  

---

### 5. Qualitative Analysis  

| Aspect | **Messi** | **Ronaldo** |
|-------|-----------|------------|
| **Primary role** | Right‑wing/false‑9/attacking midfielder | Left‑wing/centre‑forward |
| **Strengths** | • Dribbling in tight spaces (≈5.8 take‑ons/90) <br>• Vision & passing (≈2.5 key passes/90) <br>• Free‑kick mastery <br>• Low centre of gravity, acceleration | • Physical stature (1.87 m, 84 kg) <br>• Aerial dominance (≈0.4 headed goals/90) <br>• Explosive speed & powerful shot <br>• High work‑rate, adaptability across leagues |
| **Defensive work** | Moderate pressing (1.2 pressures/90) | Higher pressing (2.1 pressures/90) |
| **Leadership** | Quiet, leads by example | Vocal, demanding, often captain |
| **Injury profile** | Generally low; few major setbacks | More frequent muscle strains; 2021 partial ACL surgery |
| **Tactical impact** | Creates space, acts as “living metronome,” facilitates possession‑heavy play | Serves as “target of transition,” stretches defenses, excels in counter‑attacks and set‑pieces |

---

### 6. Socio‑Economic & Cultural Influence  

- **Club economics:** Messi’s era at Barcelona added ~€70 M/yr in revenue (merchandising & broadcast); Ronaldo’s Real Madrid spell added ~€100 M/yr in commercial revenue and a 30 % TV‑audience boost.  
- **Global branding:** Both are UNESCO‑featured sport icons; combined >1 billion social‑media followers, driving engagement rates (6‑8 %).  
- **Philanthropy:** Messi’s foundation – >€120 M in health/education projects; Ronaldo’s charitable giving – ≈€80 M (disaster relief, hospitals).  
- **Cultural legacy:** Messi symbolizes Argentine resurgence; Ronaldo embodies Portuguese national pride. Academic literature cites them in studies of hero worship, national identity, and sport‑driven globalization.

---

### 7. Comparative Strengths & Weaknesses  

| Dimension | Messi – Strengths | Messi – Weaknesses | Ronaldo – Strengths | Ronaldo – Weaknesses |
|-----------|-------------------|--------------------|---------------------|----------------------|
| Scoring | Ambidextrous finishing, free‑kick precision | Limited aerial threat | Aerial power, long‑range strike, penalty reliability | Declining pace post‑2023, occasional over‑reliance on physicality |
| Playmaking | Elite vision, passing range, ability to drop deep | Can withdraw too far from final third | Space‑creation for wingers, hold‑up play | Fewer key passes, less creative in congested midfield |
| Physical | Agility, low centre of gravity | Smaller stature (1.70 m) | Height, strength, speed, stamina | Higher injury frequency, muscle‑strain susceptibility |
| Leadership | Leads by example, calm under pressure | Low vocal presence | Motivational, demanding, often captain | May generate tension with outspoken style |

---

### 8. Bottom Line  

- **Messi** is the more complete playmaker, delivering higher assist rates, superior technical versatility, and a record‑setting individual award tally.  
- **Ronaldo** is the superior pure goal‑scorer, especially in aerial and physical contexts, and generates a larger commercial footprint and brand value.  

Both players have reshaped football’s economic landscape, set new performance standards, and left indelible cultural legacies. The “best ever” assessment ultimately hinges on the weighting of goal‑scoring dominance versus creative influence and broader off‑field impact.
"""