"""Create the teacher-facing accuracy explanation from verified experiment outputs."""
from pathlib import Path
import csv
import json
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "accuracy_review"
OUT.mkdir(parents=True, exist_ok=True)
DATA = ROOT / "output" / "customer_segmentation"
with (DATA / "full_training_test_outcomes.csv").open(newline="", encoding="utf-8") as file:
    results = {row["Model"]: row for row in csv.DictReader(file)}
manifest = json.loads((DATA / "run_manifest.json").read_text(encoding="utf-8"))

doc = Document()
section = doc.sections[0]
section.page_width = Inches(8.5)
section.page_height = Inches(11)
section.top_margin = section.bottom_margin = Inches(1)
section.left_margin = section.right_margin = Inches(1)
section.header_distance = section.footer_distance = Inches(0.45)
for name in ["Normal", "Title", "Subtitle", "Heading 1", "Heading 2", "List Bullet", "List Number", "Caption", "Header", "Footer"]:
    style = doc.styles[name]
    style.font.name = "Times New Roman"
    style.font.color.rgb = RGBColor(0, 0, 0)
    fonts = style.element.get_or_add_rPr().find(qn("w:rFonts"))
    for attr in ["asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"]:
        if fonts is not None:
            fonts.attrib.pop(qn("w:" + attr), None)
doc.styles["Normal"].font.size = Pt(12)
doc.styles["Normal"].paragraph_format.line_spacing = 1.1
doc.styles["Normal"].paragraph_format.space_after = Pt(2)
doc.styles["Title"].font.size = Pt(18)
doc.styles["Title"].font.bold = True
doc.styles["Title"].paragraph_format.space_after = Pt(6)
doc.styles["Subtitle"].font.size = Pt(12)
doc.styles["Subtitle"].font.italic = True
for name in ["Heading 1", "Heading 2"]:
    doc.styles[name].font.size = Pt(15 if name == "Heading 1" else 12)
    doc.styles[name].font.bold = True
    doc.styles[name].paragraph_format.space_before = Pt(12)
    doc.styles[name].paragraph_format.space_after = Pt(6)
    doc.styles[name].paragraph_format.keep_with_next = True
for node in doc.styles["Title"].element.xpath("./w:pPr/w:pBdr/w:bottom"):
    node.set(qn("w:val"), "nil")
footer = section.footer.paragraphs[0]
footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = footer.add_run("CSE422 project accuracy review    Page ")
run.font.size = Pt(9)
field = OxmlElement("w:fldSimple")
field.set(qn("w:instr"), "PAGE")
footer._p.append(field)

def p(text, bold=False):
    paragraph = doc.add_paragraph()
    paragraph.add_run(text).bold = bold
    return paragraph

def heading(text):
    doc.add_heading(text, level=1)

def bullet(label, text):
    paragraph = doc.add_paragraph(style="List Bullet")
    paragraph.add_run(label + " ").bold = True
    paragraph.add_run(text)

def table(headers, rows, widths, numeric_columns=()):
    t = doc.add_table(rows=1, cols=len(headers))
    t.autofit = False
    for i, width in enumerate(widths):
        t.columns[i].width = Inches(width)
    for cell, text in zip(t.rows[0].cells, headers):
        cell.text = text
    repeat = OxmlElement("w:tblHeader")
    repeat.set(qn("w:val"), "true")
    t.rows[0]._tr.get_or_add_trPr().append(repeat)
    for row in rows:
        for cell, text in zip(t.add_row().cells, row):
            cell.text = str(text)
    for r, row in enumerate(t.rows):
        for col, cell in enumerate(row.cells):
            cell.width = Inches(widths[col])
            props = cell._tc.get_or_add_tcPr()
            shading = OxmlElement("w:shd")
            shading.set(qn("w:fill"), "E9EDF2" if r == 0 else ("F6F7F8" if r % 2 == 0 else "FFFFFF"))
            props.append(shading)
            margins = OxmlElement("w:tcMar")
            for side in ["top", "left", "bottom", "right"]:
                edge = OxmlElement("w:" + side)
                edge.set(qn("w:w"), "70")
                edge.set(qn("w:type"), "dxa")
                margins.append(edge)
            props.append(margins)
            borders = OxmlElement("w:tcBorders")
            for side in ["top", "left", "bottom", "right"]:
                border = OxmlElement("w:" + side)
                for attr, value in [("val", "single"), ("sz", "4"), ("color", "D9D9D9")]:
                    border.set(qn("w:" + attr), value)
                borders.append(border)
            props.append(borders)
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_after = Pt(2)
                paragraph.paragraph_format.line_spacing = 1.0
                paragraph.paragraph_format.keep_with_next = r == 0
                if col in numeric_columns:
                    paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                for run in paragraph.runs:
                    run.font.name = "Times New Roman"
                    run.font.size = Pt(10.5)
                    run.bold = r == 0
    return t

def link(paragraph, text, url):
    h = OxmlElement("w:hyperlink")
    h.set(qn("r:id"), paragraph.part.relate_to(url, RT.HYPERLINK, is_external=True))
    r = OxmlElement("w:r")
    props = OxmlElement("w:rPr")
    color = OxmlElement("w:color"); color.set(qn("w:val"), "155788")
    props.append(color); r.append(props)
    value = OxmlElement("w:t"); value.text = text; r.append(value)
    h.append(r); paragraph._p.append(h)

doc.add_paragraph("Customer Segmentation: Accuracy Review", style="Title")
doc.add_paragraph("CSE422 project progress, explanation, and proposed extension", style="Subtitle")
p("We have improved the project beyond its original results and completed the required model comparisons. We propose asking for seven additional calendar days, subject to the instructor's approval, to run a focused set of experiments and strengthen the evidence for generalization. Further improvement is plausible, but a large accuracy increase cannot be guaranteed.")
p("The model selected by training-only cross-validation is a tuned random forest: 53.90% test accuracy, compared with 49.94% for the strongest original configuration. Tuned categorical boosting achieved the highest observed test accuracy, 54.77%. We retain the CV-selected model rather than switching winners after viewing test scores. [1]")

heading("1. Training, validation, and test outcomes")
p("The dataset contains 8,068 customers, nine usable predictors, and four target categories: A, B, C, and D. The stratified split contains 6,454 training customers and 1,614 test customers. ID is excluded from prediction. A majority-class classifier scores 28.13% on the test set, so accuracy around 54% is substantially better than that baseline. [1, 2]")
order = [
    ("Majority baseline", "Majority-class baseline"),
    ("Original decision tree", "Original decision tree"),
    ("Tuned decision tree", "Tuned decision tree"),
    ("Original KNN", "Original KNN"),
    ("Tuned KNN", "Tuned KNN"),
    ("Original neural network", "Original neural network"),
    ("Tuned neural network", "Tuned neural network"),
    ("Tuned logistic regression", "Tuned logistic regression"),
    ("Tuned random forest", "Tuned random forest (CV-selected)"),
    ("Tuned categorical boosting", "Tuned categorical boosting"),
]
rows = []
for key, label in order:
    row = results[key]
    rows.append([label] + [f"{float(row[column]) * 100:.2f}%" for column in
                          ["Full training accuracy", "CV validation accuracy", "Test accuracy"]])
table(["Model", "Full training", "5-fold CV", "Test"], rows, [3.0, 1.16, 1.17, 1.17], (1, 2, 3))
p("Reading the table: Full training accuracy is measured on all 6,454 training rows after refitting each frozen configuration. CV is the mean validation accuracy from five stratified training-only folds. Test is measured on the preserved 1,614-row holdout. All ten refits reproduced their previously stored test accuracies; no hyperparameters were changed for this document. Original configurations were re-run in the current environment. [1]")
p("The selected random forest correctly classifies 870 of 1,614 test customers, versus 806 for the original neural network: 64 additional correct predictions, or +3.97 percentage points. Boosting reaches 884 correct predictions (+4.83 points versus the original network). Small cases where test exceeds training accuracy reflect finite-sample variation; they do not mean the test rows were used for fitting. [1]")

heading("2. Why accuracy remains limited")
bullet("The available inputs do not uniquely identify the labels.", "In the training partition, 201 identical predictor profiles have conflicting labels, involving 468 customers (7.25%). Different customers can therefore look identical in the supplied inputs but belong to different categories. This suggests omitted explanatory information or label ambiguity. It does not prove that labels are wrong or establish a precise maximum achievable accuracy. [2]")
bullet("The hardest categories overlap.", "For the selected model, class B recall is 35.22%, compared with 77.53% for D. Among 372 true B customers, 107 are predicted as C and 92 as A. These errors show where the project needs better separation, rather than simply more training iterations. [3]")
bullet("Some information is missing or undocumented.", "Work experience is missing in 10.01% of training rows and family size in 4.09%. Imputation preserves records but cannot recover the true missing values. The supplied files do not define the business meaning of A-D or Var_1, and they contain no transaction recency or purchase-frequency fields. We cannot fabricate those signals. [2]")
bullet("The original models overfit; tuning reduced that gap.", "The original neural network scores 64.32% on full training data but 49.94% on test data. The tuned network scores 54.38% and 52.97%, respectively. Its smaller gap and higher test score indicate better generalization. Modest training accuracy in the tuned models could reflect regularization, limited feature information, or both; learning curves are needed before claiming underfitting or an accuracy ceiling. [1, 5]")
p("The selected forest's test accuracy has a 95% Wilson interval of 51.47%-56.32%. The forest and boosting CV means differ by only 0.17 percentage points, so this run does not establish that one algorithm is universally superior. The holdout was inspected in earlier project work; it is a development comparison, not a new external test. [1]")

heading("3. What we have completed")
bullet("A controlled modeling comparison.", "We retained decision tree, KNN, and the required neural network; added logistic regression, random forest, and native categorical boosting; and searched 12 configurations per tuned model using the same five folds. All three required classifiers improved in both CV and test accuracy. [1, 2]")
bullet("Better preprocessing and training control.", "We fit imputation, encoding, and scaling within each training fold, compared missing-value strategies and indicators, and introduced MLP early stopping and regularization. The tuned network completed without convergence warnings. [2]")
bullet("Analysis that explains the results.", "The notebook includes input/output association heatmaps, per-class reports, all-model confusion matrices and ROC/AUC, permutation importance, feature ablation, and training diagnostics. Removing Gender or Var_1 slightly reduced CV accuracy; adding sigmoid calibration worsened OOF log loss, so we did not retain it merely because it was more complex. [2, 4]")
bullet("Unsupervised analysis and uncertainty handling.", "K-Means selected five clusters using training-only silhouette comparison. A confidence policy selected without test labels achieved 71.92% accuracy on the 37.73% of test customers it accepted, deferring the rest. That is accepted-case accuracy, not 71.92% accuracy across all customers. [2, 4]")

heading("4. Why more time is reasonable, and how we will use it")
p("A short extension is justified for specific, measurable experiments. The gains already observed show that modeling choices matter, but additional time alone does not create new information. We will aim for a repeatable improvement over the current validation result, not promise 70%, 80%, or another unsupported full-coverage accuracy target.")
table(["Proposed period", "Work", "Evidence to submit"], [
    ["Day 1", "Audit A/B errors, document label/provenance gaps, and plot learning curves. Freeze the evaluation plan.", "Error summary and evidence on model capacity versus data limitations."],
    ["Days 2-3", "Test justified age bands, living-alone status, and profession/spending interactions. Compare CatBoost with focused forest/boosting tuning.", "Training-only ablation and bounded search log, including failures."],
    ["Days 4-5", "Compare a small ensemble using out-of-fold training predictions. Validate shortlisted methods with nested CV or repeated training-only splits.", "Paired model comparisons, uncertainty, macro F1, and class B recall."],
    ["Day 6", "Reassess calibration and per-class deferral coverage. Evaluate fresh compatible data only if the instructor or source can provide it.", "Probability-quality and coverage tables; independent results if available."],
    ["Day 7", "Finalize the notebook, tables, explanation demo, and report.", "Reproducible results and a clear conclusion even if accuracy plateaus."],
], [1.05, 2.9, 2.55])
p("CatBoost is an untested candidate, not an assured upgrade; it should use its native categorical treatment rather than the existing one-hot pipeline. [6] We will keep tuning inside training data and will not keep changing models to maximize the already inspected holdout. Any fresh dataset must have the same feature definitions and labels. [5]")
p("We will retain an improvement only when it is supported by validation and does not hide a deterioration in macro F1 or difficult classes. If gains do not repeat, we will report that finding and focus the final contribution on explaining the information limits and handling uncertainty responsibly.")

heading("5. Suggested explanation to the teacher")
p('"Our accuracy should be interpreted as a four-class prediction result. The majority-class baseline is about 28%, and our selected model reaches 53.90% on the existing test set. We have already improved the original neural-network result of 49.94%, and all three required classifiers improved after tuning. The data contains customers with identical observed profiles but different labels, and class B remains difficult to separate. We are not using this as an excuse: we have measured the errors, reduced overfitting, and identified the next experiments. We would value a short extension to test whether better feature combinations and categorical models produce repeatable gains. Our contribution will also show which predictions are reliable enough to accept and which need more information."')
p("If asked why we chose the forest instead of boosting: the forest had the highest training-only CV score, 53.52% versus 53.35%. Boosting's higher test score is reported transparently, but changing the winner after seeing test results would weaken the evaluation.")

heading("6. Extension request you can use or edit")
p("Dear Instructor,")
p("We respectfully request seven additional calendar days, if your course schedule permits, to complete a focused improvement and validation phase for our customer segmentation project.")
p("We have completed the required algorithms and evaluation. Tuning improved all three required classifiers, and our CV-selected model achieved 53.90% test accuracy compared with 49.94% for the strongest original configuration. We also investigated missing values, conflicting feature profiles, class-specific errors, and overfitting rather than relying only on a single accuracy figure.")
p("During the proposed extension, we will test justified feature combinations and categorical models, validate a small set of finalists, and submit an updated notebook, experiment log, training/test comparison, and revised report. We cannot guarantee a particular accuracy increase. We can commit to reporting all relevant results, including unsuccessful experiments, and explaining what the available data can and cannot support.")
p("We would appreciate your feedback on this plan and the opportunity to develop the project into a more rigorous and useful study.")
p("Sincerely,\nThe project team")

heading("Sources and verification")
for text in [
    "[1] Verified experiment exports: full_training_test_outcomes.csv and final_model_comparison.csv in output/customer_segmentation/. Full-training scores were newly computed from frozen settings; all stored test accuracies were reproduced.",
    "[2] cse422_project.ipynb: dataset audit, preprocessing, five-fold tuning, training diagnostics, and K-Means sections. Data: Customer_Category_Classifier_Dataset.csv. Training-only audit: 201 conflicting profiles and 468 affected rows.",
    "[3] selected_classifier_report.csv and confusion_pairs.csv: random-forest class performance and error counts, evaluated on 1,614 test customers.",
    "[4] feature_ablation.csv, probability_calibration.csv, confidence_policy_evaluation.csv, and run_manifest.json: training-only experiments, frozen threshold 0.525, and 609 accepted test customers.",
]:
    paragraph = p(text)
    for run in paragraph.runs:
        run.font.size = Pt(10)
para = p("[5] scikit-learn: ")
link(para, "data leakage and model-selection practices", "https://scikit-learn.org/stable/common_pitfalls.html")
para.add_run("; ")
link(para, "learning and validation curves", "https://scikit-learn.org/stable/modules/learning_curve.html")
para = p("[6] CatBoost: ")
link(para, "categorical-feature handling", "https://catboost.ai/docs/en/features/categorical-features")
for paragraph in [doc.paragraphs[-1], doc.paragraphs[-2]]:
    for run in paragraph.runs:
        run.font.size = Pt(10)
doc.core_properties.title = "Customer Segmentation: Accuracy Review"
doc.core_properties.subject = "Verified outcomes, explanation of accuracy, and proposed extension"
doc.core_properties.author = "Project team"
target = OUT / "Customer_Segmentation_Accuracy_Review.docx"
doc.save(target)
print(target)
