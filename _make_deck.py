from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
import os

INK=RGBColor(0x1A,0x1A,0x2E); ACC=RGBColor(0x8E,0x44,0xAD); TEAL=RGBColor(0x16,0xA0,0x85)
GREY=RGBColor(0x55,0x55,0x66); WHITE=RGBColor(0xFF,0xFF,0xFF); BG=RGBColor(0xF7,0xF6,0xFB)
prs=Presentation(); prs.slide_width=Inches(13.333); prs.slide_height=Inches(7.5)
BLANK=prs.slide_layouts[6]

def slide(bg=BG):
    s=prs.slides.add_slide(BLANK)
    r=s.shapes.add_shape(1,0,0,prs.slide_width,prs.slide_height); r.fill.solid()
    r.fill.fore_color.rgb=bg; r.line.fill.background(); r.shadow.inherit=False
    s.shapes._spTree.remove(r._element); s.shapes._spTree.insert(2,r._element)
    return s

def box(s,x,y,w,h): 
    tb=s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h)); tb.text_frame.word_wrap=True; return tb.text_frame

def para(tf,txt,size=18,color=INK,bold=False,first=False,bullet=False,align=PP_ALIGN.LEFT):
    p=tf.paragraphs[0] if first else tf.add_paragraph()
    p.alignment=align
    r=p.add_run(); r.text=("• "+txt) if bullet else txt
    r.font.size=Pt(size); r.font.bold=bold; r.font.color.rgb=color; r.font.name="Calibri"
    return p

def title_bar(s,txt,num):
    b=s.shapes.add_shape(1,0,0,prs.slide_width,Inches(1.15)); b.fill.solid(); b.fill.fore_color.rgb=INK
    b.line.fill.background(); b.shadow.inherit=False
    tf=b.text_frame; tf.margin_left=Inches(0.4); p=tf.paragraphs[0]; r=p.add_run(); r.text=txt
    r.font.size=Pt(26); r.font.bold=True; r.font.color.rgb=WHITE
    n=box(s,12.4,0.35,0.8,0.5); para(n,num,14,ACC,bold=True,first=True)

# 1 title
s=slide(INK)
tf=box(s,0.9,2.2,11.5,2.2)
para(tf,"CPDM-HopKAN",44,WHITE,bold=True,first=True)
para(tf,"Causal Personalized Dual-Memory KAN–Hopfield model for interpretable wearable physiological strain early-warning",22,RGBColor(0xCC,0xC0,0xE0))
tf2=box(s,0.9,4.8,11.5,1.6)
para(tf2,"Method core: KAN encoder  ⊕  dual global/personal Modern Hopfield memory",18,ACC,bold=True,first=True)
para(tf2,"PBL Review v3  ·  2026  ·  (system name TBD — see prior-art note)",14,RGBColor(0x99,0x99,0xAA))

# 2 problem
s=slide(); title_bar(s,"The problem","2")
tf=box(s,0.7,1.5,12,5.5)
para(tf,"Exertional heat illness is preventable with early warning — but a wrist wearable that issues safety-critical alerts must:",18,INK,bold=True,first=True)
for t in ["Generalize to an unseen wearer from ONE wrist device",
          "Personalize safely from that wearer's own baseline",
          "Stay calibrated and ABSTAIN when unsure (no confident wrong alarms)",
          "Degrade gracefully when a sensor drops out or motion corrupts the signal",
          "Justify every alarm with faithful, auditable evidence"]:
    para(tf,t,18,GREY,bullet=True)
para(tf,"No existing wearable heat system delivers all five as a learning mechanism.",18,ACC,bold=True)

# 3 prior art / gap
s=slide(); title_bar(s,"Prior art & the honest gap","3")
tf=box(s,0.7,1.4,12,5.6)
para(tf,"Crowded application space — differentiate on METHOD, not 'AI + wearable + heat':",18,INK,bold=True,first=True)
for t in ["Army ECTemp (core-temp from HR); Army/MIT-LL torso-sensor EHS patent",
          "HR+accel anomaly detection predicts EHS 33–69 min ahead (J Appl Physiol 2023)",
          "A published wearable 'HeatGuard' (MDPI Sensors 2026) → NAME COLLISION: rename our system",
          "KAN-AD and Modern-Hopfield-OOD exist SEPARATELY — never fused"]:
    para(tf,t,17,GREY,bullet=True)
para(tf,"Gap we fill: KAN encoder + dual global/personal Hopfield memory + gated fusion + trusted update + abstention.",17,ACC,bold=True)

# 4 method
s=slide(); title_bar(s,"Method — CPDM-HopKAN","4")
tf=box(s,0.7,1.4,12,5.6)
para(tf,"Causal KAN encoder → GRU state → two Modern Hopfield memories:",18,INK,bold=True,first=True)
for t in ["M_global: population 'safe' physiological motifs (learned)",
          "M_personal: the wearer's own trusted normal, onboarded at setup",
          "KAN-conditioned GATE fuses global vs personal by shift / motion / uncertainty",
          "Trusted decaying UPDATE: admit a new personal slot only when confidently normal",
          "Uncertainty head → ABSTAIN when evidence is inadequate",
          "Supervised risk head; memory retrieval = auditable evidence signal"]:
    para(tf,t,17,GREY,bullet=True)

# 5 architecture image (if available)
s=slide(); title_bar(s,"Architecture","5")
img=None
for cand in ["HeatGuard_diagram_architecture.png","HeatGuard_diagram_architecture_Image.png"]:
    if os.path.exists(cand): img=cand; break
if img:
    s.shapes.add_picture(img,Inches(1.2),Inches(1.4),height=Inches(5.4))
    tf=box(s,0.7,6.9,12,0.5); para(tf,"(existing architecture diagram — relabel to CPDM-HopKAN + new system name)",12,GREY,first=True)
else:
    tf=box(s,0.7,1.5,12,5); para(tf,"wearable signals + context → quality/motion gate → causal KAN encoder → {global Hopfield, personal Hopfield} → uncertainty-aware fusion → risk + confidence + evidence + action",18,GREY,first=True)

# 6 reframed evaluation
s=slide(); title_bar(s,"The key idea: what the memory must PROVE","6")
tf=box(s,0.7,1.35,12,5.7)
para(tf,"The Hopfield memory does NOT need to beat KAN-GRU on AUC. It must win where a warning device needs it — at no discrimination cost:",17,INK,bold=True,first=True)
for t in ["C1 Personalization — helps unseen wearers",
          "C2 Calibration — lower ECE / Brier (reliability)",
          "C3 Abstention — better accuracy at matched coverage",
          "C4 Robustness — smaller drop under sensor dropout",
          "C5 Faithful evidence — passes deletion/insertion tests",
          "C6 No AUC regret — discrimination stays within CI of the control"]:
    para(tf,t,17,TEAL,bullet=True)

# 7 experiment design
s=slide(); title_bar(s,"Experiment design (predeclared, leak-safe)","7")
tf=box(s,0.7,1.4,12,5.6)
for t in ["Outer leave-one-subject-out; all tuning on inner training subjects only",
          "Personal memory onboarded from held-out subject's first 30 sequences + 5-seq embargo (no leakage)",
          "9-model ablation: GRU, KAN-GRU, flat-MLP, +global, +personal, +gate, +update, +full",
          "5 seeds · bootstrap CIs · paired Wilcoxon vs the KAN-GRU control",
          "Metrics: PR/ROC, ECE/Brier, risk-coverage, sensor-dropout, faithfulness",
          "WESAD = stress proxy (NOT heat stroke); transfer test on a public Empatica-E4 exercise set"]:
    para(tf,t,17,GREY,bullet=True,first=(t.startswith("Outer")))

# 8 status / results
s=slide(); title_bar(s,"Status & honest findings","8")
tf=box(s,0.7,1.4,12,5.6)
para(tf,"Engine built, smoke-tested end-to-end; full run pending on RTX 4050 / Colab.",17,INK,bold=True,first=True)
for t in ["V1/V2 (frozen): pure one-class HopKAN trailed IF/OCSVM cross-subject — reported honestly",
          "Temporal KAN encoding IS supported (KAN-GRU strong); dual-memory not yet justified on AUC alone",
          "→ V3 reframes memory to calibration/abstention/robustness (C1–C6)",
          "Synthetic validation: full model already improved calibration + abstention at equal AUC (paired p≈0.03)"]:
    para(tf,t,16,GREY,bullet=True)
para(tf,"[Table 1/2 + figures auto-filled from cpdm_v3_summary.csv & cpdm_v3_paired.csv]",15,ACC,bold=True)

# 9 novelty/patent
s=slide(); title_bar(s,"Novelty & IP","9")
tf=box(s,0.7,1.4,12,5.6)
for t in ["Inventive kernel: dual global/personal Hopfield + KAN-conditioned gate + trusted decaying update + uncertainty abstention",
          "No found prior art fuses KAN with Hopfield associative memory for wearable strain",
          "Invention disclosure + claim sketches drafted (for university IP office / counsel)",
          "Action: keep method name CPDM-HopKAN; rename the SYSTEM; no public preprint before IP review"]:
    para(tf,t,17,GREY,bullet=True,first=(t.startswith("Inventive")))

# 10 hardware
s=slide(); title_bar(s,"Hardware feasibility","10")
tf=box(s,0.7,1.4,12,5.6)
for t in ["ESP32 wrist logger: MAX30102 (PPG/HR), GSR (EDA), MAX30205 (skin T), SHT31 (ambient), MPU-6050 (motion)",
          "Firmware skeleton: multi-rate sampling matched to the model + sensor-present flags + alert/abstain hook",
          "Demo targets: streaming latency, battery, graceful sensor-dropout, alert UX",
          "Safety: research prototype only; IRB-approved safe self-logging; NO induced heat exposure"]:
    para(tf,t,17,GREY,bullet=True,first=(t.startswith("ESP32")))

# 11 roadmap
s=slide(); title_bar(s,"Roadmap","11")
tf=box(s,0.7,1.4,12,5.6)
for i,t in enumerate(["Run the 9-model x 5-seed grid on WESAD (RTX/Colab) → fill results",
          "Confirm the C1–C6 wins (or redesign the memory) with paired stats",
          "Transfer to the public Empatica-E4 exercise dataset + PSI strain ladder",
          "Faithfulness + sensor-dropout on the final model",
          "ESP32 reduction-to-practice + IRB safe pilot",
          "Submit paper (JBHI/EMBC/Sensors) after IP review"]):
    para(tf,f"{i+1}. {t}",17,GREY,first=(i==0))

# 12 ethics/close
s=slide(INK); tf=box(s,0.9,2.4,11.5,3)
para(tf,"Honest, safe, reproducible — by design",30,WHITE,bold=True,first=True)
para(tf,"Stress proxy ≠ heat stroke · no leakage · negatives reported · no unsafe heat exposure · IP via counsel",18,RGBColor(0xCC,0xC0,0xE0))
para(tf,"That rigor is exactly what makes the paper publishable and the invention defensible.",16,ACC,bold=True)

prs.save("CPDM_HopKAN_Review_v3.pptx")
print("saved CPDM_HopKAN_Review_v3.pptx  slides:",len(prs.slides._sldIdLst))
