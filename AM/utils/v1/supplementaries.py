import json
import logging
import math
import random
from io import BytesIO
import numpy as np
from pypdf import PdfReader
from redis.exceptions import RedisError
from PROBITASAPI.redis import r
from rest_framework.response import Response
from rest_framework import status

def check_assessment_participation(
    hr_staff_ids,
    submitted_validator_ids,
    hr_assessments,
) -> int:


    staff_set = set(hr_staff_ids)
    validator_set = set(submitted_validator_ids)
    if not staff_set:
        raise ValueError("hr_staff_ids must contain the full HR staff population.")


    if len(hr_staff_ids) != len(staff_set):
        raise ValueError("hr_staff_ids must not contain duplicate IDs.")

    if len(submitted_validator_ids) != len(validator_set):
        raise ValueError("submitted_validator_ids must contain distinct IDs.")
   
    if not validator_set.issubset(staff_set):
        raise ValueError("Every submitted validator ID must belong to hr_staff_ids.")

    if set(hr_assessments) != validator_set:
        raise ValueError("Each submitted validator must have exactly one HR assessment.")

    required_count = (2 * len(staff_set) + 2) // 3
    
    if len(validator_set) < required_count:
        raise ValueError(
            f"Insufficient HR assessment participation: at least {required_count} "
            f"of {len(staff_set)} HR staff IDs must submit assessments."
        )

    return required_count

def get_hr_screeners(screener_ids, reporter_ids, subject_ids):
    excluded_ids = set(reporter_ids) | set(subject_ids)
    eligible_screeners = list(dict.fromkeys(
        screener_id for screener_id in screener_ids if screener_id not in excluded_ids
    ))
    selection_count = math.ceil(len(eligible_screeners) * 2 / 3)
    screeners= random.sample(eligible_screeners, selection_count)

    r.publish(
        "supplementary_event",
        json.dumps({
            "event":"hrscreeners_checked"
        })
    )

    
    return screeners


def get_approving_bodies_screeners(subject_ids, screener_ids):
    excluded_ids = set(subject_ids)
    eligible_screeners = list(dict.fromkeys(
        screener_id for screener_id in screener_ids if screener_id not in excluded_ids
    ))
    selection_count = math.ceil(len(eligible_screeners) * 2 / 3)
    screeners = random.sample(eligible_screeners, selection_count)

    r.publish(
        "supplementary_event",
        json.dumps({
            "event":"approvingbodiesscreeners_checked"
        })
    )

    return screeners


def get_cosine_similarity(reports_vector, threshold=0.8):

    report_ids = list(reports_vector.keys())

    vectors = np.asarray(
        list(reports_vector.values()),
        dtype=np.float32
    )

    if vectors.ndim != 2 or not np.all(np.isfinite(vectors)):
        raise ValueError("Report vectors must be a finite, rectangular array.")

    norms = np.linalg.norm(vectors, axis=1)
    if not np.all(np.isfinite(norms)):
        raise ValueError("Report vector norms must be finite.")

    if np.any(norms == 0):
        raise ValueError("Zero vectors cannot be compared")

    normalized_vectors = vectors / norms[:, np.newaxis]

    similarity_matrix = normalized_vectors @ normalized_vectors.T

    similar_reports = []

    for i in range(len(report_ids)):
        for j in range(i + 1, len(report_ids)):

            similarity = similarity_matrix[i, j]

            if similarity >= threshold:

                similar_reports.append({
                    "report_id_1": report_ids[i],
                    "report_id_2": report_ids[j],
                    "similarity": float(similarity)
                })

    try:
        r.publish("supplementary_event", json.dumps({"event": "cosinesimilarities_checked"}))
    except RedisError:
        logging.getLogger(__name__).warning("Unable to publish cosine similarity event.")

    return Response({"similar_reports": similar_reports}, status=status.HTTP_201_CREATED)

def get_text_from_pdf(pdfs) -> str:
    if isinstance(pdfs, bytes):
        pdfs = BytesIO(pdfs)

    reader = PdfReader(pdfs)

   
    pages_text = []
    for page, text in enumerate(reader.pages):

       pages_text.append(f"Page {page + 1}:\n{text.extract_text()}\n")

    return "\n".join(pages_text)
