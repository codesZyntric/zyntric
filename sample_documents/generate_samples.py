import sys
from pathlib import Path
import fitz

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "sample_documents"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def make_pdf(path: Path, lines: list[str]) -> None:
    doc = fitz.open()
    page = doc.new_page()
    y = 60
    for line in lines:
        page.insert_text((50, y), line, fontsize=11)
        y += 20
    doc.save(str(path))
    doc.close()


if __name__ == "__main__":
    make_pdf(
        OUT_DIR / "rahul_sharma_profile.pdf",
        [
            "Faculty Profile Record",
            "Name: Rahul Sharma",
            "Department: Computer Science",
            "Designation: Professor",
            "Experience: 12 years",
            "Salary: ₹85,000",
            "Specialization: Artificial Intelligence",
            "Research publications: 23",
        ],
    )
    make_pdf(
        OUT_DIR / "meridian_labs_10_facts.pdf",
        [
            "Meridian BioLabs — Institutional Overview",
            "Organization Name: Meridian BioLabs",
            "Founded Year: 2018",
            "Headquarters City: Bengaluru",
            "Primary Focus: Agricultural Genomics",
            "Public Grant Count: 14",
            "Lead Scientist: Dr. Ananya Verma",
            "Team Size: 42 researchers",
            "Internal Project Codename: Project Helios-9X",
            "Annual Operating Reserve: ₹4,75,00,000",
            "Accreditation Status: ISO-17025 Certified",
        ],
    )
    print("Generated sample PDFs in", OUT_DIR)
