import logging
import math
import time
from typing import get_args, get_origin

import requests
from django.conf import settings
from pydantic import ValidationError

from AM.interfaces.v1 import (
    ConstructAnalysisInterface,
    ReportComparisonsInterface,
    ReportSummaryInterface,
)
from PROBITASAPI.privatenetwork import llm_client, text_embedding_client
from AM.utils.v1.supplementaries import get_text_from_pdf
from rest_framework.response import Response
from rest_framework import status


logger = logging.getLogger(__name__)


class InvalidModelOutputError(ValueError):
    """Raised when a model response does not match its established API schema."""

    def __init__(self, message, error_code="invalid_model_output", diagnostic_detail=""):
        super().__init__(message)
        self.error_code = error_code
        self.diagnostic_detail = diagnostic_detail or message


class RetryableStructuredOutputError(InvalidModelOutputError):
    """A completed model response failed structured validation and may be retried once."""


def _safe_schema_error_path(response_schema, location):
    """Keep schema field names; hide arbitrary keys copied from model output."""
    current_type = response_schema
    safe_parts = []

    for part in location:
        model_fields = getattr(current_type, "model_fields", None)
        if model_fields is not None:
            field = model_fields.get(part) if isinstance(part, str) else None
            if field is None:
                safe_parts.append("<unknown-field>")
                current_type = None
            else:
                safe_parts.append(part)
                current_type = field.annotation
            continue

        origin = get_origin(current_type)
        args = get_args(current_type)
        if origin is dict:
            safe_parts.append("<key>")
            current_type = args[1] if len(args) > 1 else None
        elif origin in (list, tuple, set, frozenset):
            safe_parts.append("[index]")
            current_type = args[0] if args else None
        else:
            safe_parts.append("<value>")
            current_type = None

    return ".".join(safe_parts) or "<root>"


def _timed_model_call(operation, call):
    started_at = time.monotonic()
    try:
        result = call()
    except Exception as exc:
        logger.warning(
            "Ollama operation failed: operation=%s duration_seconds=%.3f error_type=%s",
            operation,
            time.monotonic() - started_at,
            type(exc).__name__,
        )
        raise
    logger.info(
        "Ollama operation completed: operation=%s duration_seconds=%.3f",
        operation,
        time.monotonic() - started_at,
    )
    return result


def _validated_chat_content(response, response_schema):
    message = getattr(response, "message", None)
    content = getattr(message, "content", None)
    thinking = getattr(message, "thinking", None)

    logger.info(
        "Ollama chat metadata: schema=%s content_chars=%s thinking_chars=%s "
        "done=%s done_reason=%s total_ns=%s load_ns=%s prompt_tokens=%s "
        "prompt_eval_ns=%s generated_tokens=%s eval_ns=%s",
        response_schema.__name__,
        len(content) if isinstance(content, str) else 0,
        len(thinking) if isinstance(thinking, str) else 0,
        getattr(response, "done", None),
        getattr(response, "done_reason", None),
        getattr(response, "total_duration", None),
        getattr(response, "load_duration", None),
        getattr(response, "prompt_eval_count", None),
        getattr(response, "prompt_eval_duration", None),
        getattr(response, "eval_count", None),
        getattr(response, "eval_duration", None),
    )
    if getattr(response, "done_reason", None) == "length":
        raise InvalidModelOutputError(
            f"Ollama hit the generation limit for {response_schema.__name__}.",
            error_code="generation_limit",
            diagnostic_detail=(
                f"{response_schema.__name__} generation stopped at the configured token limit "
                "before final structured content was complete."
            ),
        )
    if getattr(response, "done", None) is False:
        raise InvalidModelOutputError(
            f"Ollama returned an incomplete response for {response_schema.__name__}.",
            error_code="incomplete_model_response",
            diagnostic_detail=f"Ollama marked {response_schema.__name__} output as incomplete.",
        )
    if not isinstance(content, str) or not content.strip():
        raise InvalidModelOutputError(
            f"Ollama returned no structured content for {response_schema.__name__}.",
            error_code="empty_model_output",
            diagnostic_detail=f"Ollama returned no final structured content for {response_schema.__name__}.",
        )
    try:
        parsed = response_schema.model_validate_json(content)
    except ValidationError as exc:
        # Log only schema paths and Pydantic error codes. Never log the model
        # response or Pydantic's `input`/`msg` fields, which may contain report
        # content or other sensitive material.
        validation_errors = [
            {
                "path": _safe_schema_error_path(
                    response_schema, error.get("loc", ())
                ),
                "type": error.get("type", "unknown"),
            }
            for error in exc.errors(include_input=False, include_url=False)
        ]
        logger.warning(
            "Ollama response content does not match its schema: schema=%s "
            "done=%s done_reason=%s eval_count=%s prompt_eval_count=%s "
            "validation_errors=%s",
            response_schema.__name__,
            getattr(response, "done", None),
            getattr(response, "done_reason", None),
            getattr(response, "eval_count", None),
            getattr(response, "prompt_eval_count", None),
            validation_errors,
        )
        safe_summary = "; ".join(
            f"{error['path']} ({error['type']})" for error in validation_errors
        ) or "<root> (unknown_validation_error)"
        raise RetryableStructuredOutputError(
            f"Ollama returned invalid structured content for {response_schema.__name__}.",
            error_code="invalid_structured_output",
            diagnostic_detail=(
                f"{response_schema.__name__} validation failed at: {safe_summary}"
            ),
        ) from None
    except ValueError:
        logger.warning(
            "Ollama response could not be parsed as structured JSON: schema=%s "
            "done=%s done_reason=%s eval_count=%s prompt_eval_count=%s",
            response_schema.__name__,
            getattr(response, "done", None),
            getattr(response, "done_reason", None),
            getattr(response, "eval_count", None),
            getattr(response, "prompt_eval_count", None),
        )
        raise InvalidModelOutputError(
            f"Ollama returned invalid structured content for {response_schema.__name__}.",
            error_code="invalid_structured_json",
            diagnostic_detail=(
                f"The final model content was not valid JSON for {response_schema.__name__}."
            ),
        ) from None
    return parsed.model_dump(mode="json")

def _structured_chat(operation, messages, response_schema):
    effective_think = False if operation in {
        "report_summary",
        "construct_analysis",
        "report_comparison",
    } else None
    options = {
        key: value
        for key, value in {
            "num_ctx": settings.AM_OLLAMA_NUM_CTX,
            "num_predict": settings.AM_OLLAMA_NUM_PREDICT,
        }.items()
        if value is not None
    }
    logger.info(
        "Ollama structured request: operation=%s think=%s num_ctx=%s num_predict=%s",
        operation,
        effective_think,
        options.get("num_ctx"),
        options.get("num_predict"),
    )
    response = _timed_model_call(
        operation,
        lambda: llm_client.chat(
            model="qwen3.5:9b",
            messages=messages,
            format=response_schema.model_json_schema(),
            stream=False,
            think=effective_think,
            options=options or None,
            keep_alive=settings.AM_OLLAMA_KEEP_ALIVE,
        ),
    )
    started_at = time.monotonic()
    try:
        return _validated_chat_content(response, response_schema)
    finally:
        logger.info(
            "Ollama output validation: operation=%s duration_seconds=%.3f",
            operation,
            time.monotonic() - started_at,
        )


def get_construct_analysis(
    report_files,
    report_files_urls,
    report_image,
    report_image_urls,
    hr_assessments
):

    if not report_files and not report_files_urls:
        raise ValueError("report_files or report_files_urls must be provided.")

    preparation_started_at = time.monotonic()
    # Download images supplied through URLs
    downloaded_images = []
    downloaded_report_files=[]

    for image_url in report_image_urls or []:
        image_response = requests.get(image_url, timeout=15)
        image_response.raise_for_status()

        downloaded_images.append(image_response.content)

    for report_file in report_files_urls or []:
        file_response = requests.get(report_file , timeout=15)
        file_response.raise_for_status()

        downloaded_report_files.append(file_response.content)

    logger.info(
        "Construct analysis inputs received: uploaded_pdfs=%s pdf_urls=%s "
        "uploaded_images=%s image_urls=%s assessment_entries=%s assessment_chars=%s",
        len(report_files or []),
        len(report_files_urls or []),
        len(report_image or []),
        len(report_image_urls or []),
        len(hr_assessments or {}),
        sum(len(value) for value in (hr_assessments or {}).values()),
    )

    # Combine uploaded images and downloaded images
    images = (report_image or []) + downloaded_images
    pdfs = (report_files or []) + downloaded_report_files
    reports_context = "\n\n".join(get_text_from_pdf(pdf) for pdf in pdfs)
    extracted_hr_assessments = hr_assessments or {}
    logger.info(
        "Construct analysis content prepared: pdf_count=%s extracted_text_chars=%s image_count=%s",
        len(pdfs),
        len(reports_context),
        len(images),
    )

    prompt = f"""
        You are a behavioral construct analysis component within PROBITAS,
        an AI-based behavioral analytics API framework for proof-of-concept
        corruption-risk assessment.

        TASK
        Analyze the provided reported claims and their supporting evidence
        against the four constructs of Dark Tetrad theory. Evaluate each
        construct independently and score only claims that have sufficient
        supporting evidence.

        CONSTRUCT DEFINITIONS

        Construct 1 — Narcissism
        Relevant behavioral indicators may include grandiosity, entitlement,
        an exaggerated sense of self-importance, and lack of empathy.

        Construct 2 — Machiavellianism
        Relevant behavioral indicators may include manipulativeness,
        deceitfulness, and a focus on self-interest.

        Construct 3 — Psychopathy
        Relevant behavioral indicators may include impulsivity, callousness,
        and lack of empathy.

        Construct 4 — Everyday Sadism
        Relevant behavioral indicators may include enjoyment derived from
        inflicting pain, suffering, or humiliation on others.

        EVIDENCE ASSESSMENT
        1. Evaluate the evidence supporting each reported claim before assigning
           a construct score.
        2. Distinguish direct evidence, corroborated accounts, indirect evidence,
           and unsupported assertions.
        3. Assess whether the evidence is relevant to the specific behavioral
           indicator and construct being evaluated.
        4. Do not treat an allegation as an established fact merely because it
           appears in a report.
        5. Do not infer intent, motive, repeated behavior, or enjoyment of harm
           unless the evidence supports that inference.
        6. If evidence is insufficient, contradictory, ambiguous, or irrelevant,
           mark the claim as insufficiently supported under the output schema.
           Do not compensate for missing evidence by increasing the score.
        7. Where evidence supports multiple plausible interpretations, preserve
           that uncertainty rather than selecting the most incriminating
           interpretation by default.

        SCORING
        Apply the scoring scale and evidence-sufficiency criteria defined by the
        system's scoring specification. Score each construct independently,
        using only evidence relevant to its behavioral indicators.

        A higher construct score must reflect stronger evidence of relevant
        reported behavioral patterns under the specified scoring methodology.
        It must not be interpreted as a clinical diagnosis, a definitive
        personality classification, proof of corruption, or proof of criminal
        intent.

        Do not invent numerical thresholds, weights, probabilities, or scoring
        rules that are not provided by the system's scoring specification.
        If the scoring specification or required input is missing, follow the
        output schema's designated insufficient-information behavior.

        SCIENTIFIC CONTEXT
        Research on the Dark Triad, comprising narcissism, Machiavellianism,
        and psychopathy, has reported associations with certain outcomes that
        may be considered advantageous in particular contexts, including
        bravery, creativity, career success, and leadership emergence or roles.
        Such findings are context-dependent and must not be treated as universal
        effects or evidence that any individual possessing a relevant behavioral
        indicator will achieve these outcomes.

        The Dark Tetrad extends the Dark Triad by including everyday sadism.
        Do not assume that findings about the Dark Triad automatically apply
        to everyday sadism or to the Dark Tetrad as a whole.

        OUTPUT REQUIREMENTS
        Return the analysis exclusively in the JSON structure defined by the
        provided response schema.

        For every construct, ensure that the analysis:
        - identifies the relevant reported claims and supporting evidence;
        - explains the connection between the evidence and the specific
          behavioral indicators;
        - distinguishes supported findings from uncertainty or insufficient
          evidence; and
        - avoids conclusions that exceed what the available evidence supports.

        Do not add fields that are not permitted by the response schema.
        Do not provide a clinical diagnosis or present construct scores as
        standalone proof of corruption.

        HR ASSESSMENT:  
        {extracted_hr_assessments}

        EXTRACTED REPORT CONTENT:
        {reports_context}

        VISUAL EVIDENCE:
        Analyze the attached images as additional supporting evidence.
        Do not assume that an image independently establishes an allegation.
    """

    logger.info(
        "AM input preparation: operation=construct_analysis duration_seconds=%.3f",
        time.monotonic() - preparation_started_at,
    )
    construct_analysis = _structured_chat(
        "construct_analysis",
        [{"role": "user", "content": prompt, "images": images}],
        ConstructAnalysisInterface,
    )

    return Response({
       "construct_analysis":construct_analysis
    }, status=status.HTTP_201_CREATED)


def get_report_comparison(report_files, report_files_urls):

    if not report_files and not report_files_urls:
        raise ValueError("report_files or report_files_urls must be provided.")

    if report_files is not None and not isinstance(report_files, dict):
        raise ValueError("report_files must map external report IDs to PDFs.")

    preparation_started_at = time.monotonic()
    report_files = report_files or {}
    report_files_urls = report_files_urls or {}
    extracted_reports = {}
    downloaded_reports = {}
   
    for external_report_id, pdf_file_url in report_files_urls.items():

        file_response = requests.get(pdf_file_url, timeout=15)
        file_response.raise_for_status()
        downloaded_reports[external_report_id] = file_response.content

    for external_report_id, pdf_file in report_files.items():
        extracted_reports[external_report_id] = get_text_from_pdf(pdf_file)


    for external_report_id, pdf_file in downloaded_reports.items():
        extracted_reports[external_report_id] = get_text_from_pdf(pdf_file)

    reports_context = "\n\n".join(
        f"""
        External Report ID: {external_report_id}

        Report Content:
        {report_text}
        """
        for external_report_id, report_text in extracted_reports.items()
    )

    prompt =  f"""

                You are a behavioral construct analysis component within PROBITAS, an AI-based behavioral analytics API framework for proof-of-concept corruption-risk assessment.

                ### TASK

                You are provided with extracted texts from multiple reports, each identified by its corresponding `external_report_id`.

                Compare the semantic content of each report against every other report and determine whether they describe or refer to the same underlying event or different events.

                Do not rely solely on matching keywords or phrases. Consider the context, entities involved, actions, circumstances, locations, dates, and other relevant event details when determining semantic similarity.

                ### COMPARISON RULES

                For each pair of reports, assign exactly one of the following comparison statuses:

                - `Similar`: The reports describe or refer to the same underlying event.
                - `Not Similar`: The reports describe clearly distinct or unrelated events.
                - `Probably Similar`: The reports share substantial contextual or event-related similarities, but the available information is insufficient to confidently establish whether they refer to the same event.

                ### RESPONSE REQUIREMENTS

                Return exclusively the JSON structure defined by the provided response schema.

                The outer dictionary must use the `external_report_id` of the reference report as its key.

                The value of each outer dictionary entry must be another dictionary containing:

                - **Inner key:** The `external_report_id` of the report being compared against the reference report.
                - **Inner value:** The assigned comparison status.

                Compare every report against every other report, but do not compare a report against itself.

                Ensure that each unique pair of reports is represented only once. Do not include additional fields or explanatory text outside the permitted response schema.

                ### REPORTS

                {reports_context}
                """

    logger.info(
        "AM input preparation: operation=report_comparison duration_seconds=%.3f",
        time.monotonic() - preparation_started_at,
    )
    report_comparison = _structured_chat(
        "report_comparison",
        [{"role": "user", "content": prompt}],
        ReportComparisonsInterface,
    )

    return Response (
        report_comparison,
        status=status.HTTP_201_CREATED
    )


def get_report_summary(report_files, report_files_urls):

    if not report_files and not report_files_urls:
        raise ValueError("report_files or report_files_urls must be provided.")
    preparation_started_at = time.monotonic()
    extracted_report = []
    downloaded_report = []
   
    for pdf_file_url in report_files_urls or []:

        file_response = requests.get(pdf_file_url, timeout=15)
        file_response.raise_for_status()
        downloaded_report.append(file_response.content)

    for pdf_file in report_files or []:
        extracted_report.append(get_text_from_pdf(pdf_file))


    for pdf_file in downloaded_report:
        extracted_report.append(get_text_from_pdf(pdf_file))

    reports_context = "\n\n".join(extracted_report)

    prompt =  f"""

                You are a behavioral construct analysis component within PROBITAS, an AI-based behavioral analytics API framework for proof-of-concept corruption-risk assessment.

                ### TASK

                You are provided with the extracted text of a complaint report.

                Analyze the provided text and produce a concise, objective, and factual summary of the reported incident.

                ### SUMMARIZATION GUIDELINES

                1. Identify the primary incident, including the actions or circumstances described in the complaint.
                2. Preserve relevant details, including individuals or entities involved, dates, locations, events, and allegations, whenever available.
                3. Maintain the original meaning and context of the complaint without introducing information that is not explicitly supported by the extracted text.
                4. Distinguish between alleged actions and established facts. Do not present allegations as verified events.
                5. Exclude irrelevant information, redundant statements, and incidental details that do not contribute to understanding the reported incident.
                6. Do not infer motives, assign responsibility, establish guilt, or make psychological or behavioral judgments about the individuals involved.
                7. If the extracted text is incomplete, ambiguous, or insufficient to establish certain details, do not fabricate or speculate about the missing information.

                ### RESPONSE REQUIREMENTS

                Return exclusively the JSON structure defined by the provided response schema.

                Do not add fields that are not permitted by the response schema. Ensure that the generated summary is coherent, concise, and grounded entirely in the supplied report.

                ### COMPLAINT REPORT

                {reports_context}
                """
                
    logger.info(
        "AM input preparation: operation=report_summary duration_seconds=%.3f",
        time.monotonic() - preparation_started_at,
    )
    report_summary = _structured_chat(
        "report_summary",
        [{"role": "user", "content": prompt}],
        ReportSummaryInterface,
    )

    return Response({
       "report_summary": report_summary
    }, status=status.HTTP_201_CREATED)


    
def get_vector_embedding(report_summary):

    if not report_summary:
        raise ValueError("report_summary must be provided.")

    embedding_response = _timed_model_call(
        "vector_embedding",
        lambda: text_embedding_client.embed(
            model='qwen3-embedding:8b',
            input=report_summary
        ),
    )
    logger.info(
        "Ollama embedding metadata: total_ns=%s load_ns=%s prompt_tokens=%s",
        getattr(embedding_response, "total_duration", None),
        getattr(embedding_response, "load_duration", None),
        getattr(embedding_response, "prompt_eval_count", None),
    )
    vectors = getattr(embedding_response, "embeddings", None)
    if not vectors or len(vectors) != 1 or not vectors[0]:
        raise InvalidModelOutputError(
            "The embedding model returned an invalid vector response.",
            error_code="invalid_embedding_response",
            diagnostic_detail="The embedding endpoint returned no single non-empty vector.",
        )
    vector_embedding = [float(value) for value in vectors[0]]
    if not all(math.isfinite(value) for value in vector_embedding):
        raise InvalidModelOutputError(
            "The embedding model returned non-finite vector values.",
            error_code="invalid_embedding_values",
            diagnostic_detail="The embedding endpoint returned non-finite vector values.",
        )
    return Response (
        {"vector_embedding": vector_embedding},
        status=status.HTTP_201_CREATED
    )

