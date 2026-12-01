"""Conservative, media-independent evidence fusion; no calibrated probabilities.

Evidence groups have precedence rather than additive scores: broken custody
requires review, strong technical evidence dominates, reliable contradictions
identify context, and verified provenance supports file authenticity only.
"""
import math
import logging
import re


log = logging.getLogger(__name__)


def _dict(value):
    return value if isinstance(value, dict) else {}


def _list(value):
    return value if isinstance(value, (list, tuple)) else []


def _status(value):
    return str(value or '').strip().upper()


def _confidence(value):
    if isinstance(value, bool):
        return 0
    if _status(value) in {'HIGH', 'HIGH_CONFIDENCE'}:
        return 90
    try:
        number = float(value)
        return (number * 100 if 0 <= number <= 1 else number) if math.isfinite(number) and 0 <= number <= 100 else 0
    except (TypeError, ValueError):
        return 0


def _has_claims(value):
    try:
        return not isinstance(value, bool) and int(value) > 0
    except (ValueError, TypeError, OverflowError):
        return False


def _available(value):
    return bool(value) and value.get('ready_for_next_agent') is not False and _status(value.get('status')) in {'SUCCESS', 'COMPLETED', 'OK'}


def _safe(value):
    """Copy diagnostic outputs into strict JSON-compatible primitives."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value]
    return str(value)


def _forensic_evidence(forensics):
    """Separate suspicious findings from clean checks without changing verdicts."""
    suspicious, clean = [], []
    for item in _list(forensics.get('explainability')):
        item = _dict(item)
        result = str(item.get('result') or '').strip()
        contribution = item.get('contribution_to_score')
        if not result:
            continue
        if isinstance(contribution, (int, float)) and not isinstance(contribution, bool) and contribution < 0:
            suspicious.append(result)
        elif (contribution == 0
              and item.get('execution_state') == 'RAN_AND_FOUND_NOTHING'
              and result.lower().startswith(('no ', 'frame-to-frame consistency', 'lip movement'))):
            clean.append(result)
    return list(dict.fromkeys(suspicious)), list(dict.fromkeys(clean))


def _flag_family(flag):
    value = _status(flag)
    if any(token in value for token in ('FACE_', 'EYE_', 'EAR_', 'NO_EYES')):
        return 'face_geometry'
    if 'LIGHTING_DIRECTION' in value:
        return 'lighting'
    if any(token in value for token in ('TEXTURE_', 'EDGE_', 'BLENDING', 'SEAM')):
        return 'texture_blending'
    if any(token in value for token in ('NOISE_', 'FREQUENCY_', 'FFT_', 'GAN_')):
        return 'noise_frequency'
    if any(token in value for token in ('HAND_', 'FINGER_')):
        return 'hand_geometry'
    return 'other'


def _region_evidence(forensics, whole_evidence_accepted=False):
    """Qualify crop findings; heuristic multiplicity is not independence."""
    findings = _dict(_dict(forensics).get('raw_findings'))
    analysis = _dict(findings.get('photographic_regions'))
    composite_layout = _status(analysis.get('classification')) == 'COMPOSITE_WITH_PHOTOGRAPHIC_REGIONS'
    whole_families = {_flag_family(flag) for flag in _list(forensics.get('all_flags'))}
    accepted, screening = [], []
    total_points = 0
    accepted_families = set()
    for region in _list(analysis.get('regions')):
        region = _dict(region)
        region_id = str(region.get('region_id') or 'unknown-region')
        box = _list(region.get('bounding_box'))
        base = {'region_id': region_id, 'coordinates': box}
        if (region.get('analysis_status') != 'COMPLETE'
                or region.get('region_classification') not in {'PHOTOGRAPHIC_REGION', 'STANDALONE_PHOTOGRAPH'}):
            screening.append({**base, 'reason': 'REGION_ANALYSIS_NOT_RELIABLY_APPLICABLE'})
            continue
        modules = _dict(region.get('forensic_findings'))
        face = _dict(modules.get('face_artifacts'))
        scene = _dict(modules.get('scene_texture_lighting_edges'))
        noise = _dict(modules.get('noise_frequency'))
        hands = _dict(modules.get('hand_artifacts'))
        reliable_faces = [item for item in _list(face.get('face_analyses'))
                          if min(_dict(item).get('bounding_box', {}).get('w', 0),
                                 _dict(item).get('bounding_box', {}).get('h', 0)) >= 48
                          and _dict(item).get('eyes_detected', 0) >= 2]
        face_reliable = (_status(face.get('module_status')) == 'OK'
                         and _status(face.get('coverage_status')) in {'', 'COMPLETE'}
                         and face.get('faces_found', len(_list(face.get('face_analyses')))) == 1
                         and len(reliable_faces) == 1)
        flags = []
        for module_name, module in (('face_artifacts', face), ('scene', scene),
                                    ('noise_frequency', noise), ('hand_artifacts', hands)):
            for flag in _list(module.get('flags')):
                flags.append((module_name, str(flag), _flag_family(flag)))
        candidate_families = set()
        rejected_reasons = []
        for module_name, flag, family in flags:
            reason = None
            if family == 'hand_geometry':
                reason = 'HAND_HEURISTIC_IS_SCREENING_ONLY'
            elif family == 'face_geometry' and composite_layout:
                reason = 'COMPOSITE_SCREENSHOT_FACE_HEURISTIC_SCREENING_ONLY'
            elif family == 'face_geometry' and not face_reliable:
                reason = 'SMALL_PARTIAL_OR_MULTI_SUBJECT_FACE_COVERAGE'
            elif family == 'lighting':
                reason = 'LIGHTING_VARIATION_IS_NOT_INDEPENDENT_ALONE'
            elif family == 'other':
                reason = 'UNCLASSIFIED_HEURISTIC_FAMILY'
            elif family in whole_families and whole_evidence_accepted:
                reason = 'DUPLICATES_WHOLE_IMAGE_EVIDENCE_FAMILY'
            if reason:
                rejected_reasons.append(reason)
                screening.append({**base, 'module': module_name, 'family': family,
                                  'signal': flag, 'reason': reason})
            else:
                candidate_families.add(family)
        # Lighting becomes corroborative only alongside a separately applicable
        # family; repeated face/catchlight flags still count as one family.
        if any(family == 'lighting' for _, _, family in flags) and candidate_families:
            if 'lighting' not in whole_families:
                candidate_families.add('lighting')
        # The same family observed in another crop is not independent evidence.
        candidate_families -= accepted_families
        if len(candidate_families) >= 2:
            points = min(20, 5 * len(candidate_families))
            total_points += points
            accepted_families.update(candidate_families)
            accepted.append({**base, 'source': 'region_correlated_forensic_support',
                             'families': sorted(candidate_families),
                             'manipulated': points,
                             'reason': 'TWO_OR_MORE_APPLICABLE_EVIDENCE_FAMILIES; REGION_CAP_20'})
        elif flags:
            screening.append({**base, 'families': sorted(candidate_families),
                              'reason': 'INSUFFICIENT_INDEPENDENT_EVIDENCE_FAMILIES'})
    return min(total_points, 30), accepted, screening


def _support_scores(*, trusted_provenance=False, verified_reference=False,
                    strong_manipulation=False, declared_generative=False,
                    contradiction=False, context_conflict=False, region_points=0,
                    confirmed_news_card_alteration=False,
                    reviewed_news_card_original=False):
    """Independent policy support points. Absence and clean checks add zero."""
    scores = {'authentic': 0, 'manipulated': 0, 'misleading_context': 0}
    trace = []
    if trusted_provenance:
        scores['authentic'] = 80
        trace.append({'source': 'trusted_c2pa_signature_asset_binding_and_integrity',
                      'channel': 'cryptographic_provenance', 'authentic': 80})
    elif verified_reference:
        scores['authentic'] = 70
        trace.append({'source': 'verified_source_linked_exact_or_geometric_image_match',
                      'channel': 'visual_reference_linkage', 'authentic': 70})
    if strong_manipulation:
        scores['manipulated'] = max(scores['manipulated'], 80)
        trace.append({'source': 'high_confidence_whole_image_forensic_verdict',
                      'channel': 'pixel_forensics', 'manipulated': 80})
    if declared_generative:
        scores['manipulated'] = max(scores['manipulated'], 90)
        trace.append({'source': 'trusted_c2pa_generative_media_declaration',
                      'channel': 'cryptographic_provenance', 'manipulated': 90})
    if region_points:
        scores['manipulated'] = min(100, scores['manipulated'] + region_points)
    if confirmed_news_card_alteration:
        scores['manipulated'] = max(scores['manipulated'], 85)
        trace.append({'source': 'reviewed_news_card_visual_and_headline_comparison',
                      'channel': 'visual_context_comparison', 'manipulated': 85})
    if reviewed_news_card_original:
        scores['authentic'] = max(scores['authentic'], 65)
        trace.append({'source': 'exact_hash_match_to_reviewed_local_news_card',
                      'channel': 'reviewed_local_reference', 'authentic': 65})
    if contradiction:
        scores['misleading_context'] = 80
        trace.append({'source': 'trusted_context_contradiction',
                      'channel': 'textual_claim_verification', 'misleading_context': 80})
    elif context_conflict:
        scores['misleading_context'] = 35
        trace.append({'source': 'conflicting_contextual_evidence',
                      'channel': 'textual_claim_verification', 'misleading_context': 35})
    return scores, trace


def _screening_support(forensics, crossref, region_points=0):
    """Return non-calibrated directional screening points and observations.

    Families, rather than individual flags, are counted so correlated facial or
    crop findings cannot inflate the practical assessment. Diagnostic-only
    observations and clean checks deliberately receive no directional points.
    """
    f, c = _dict(forensics), _dict(crossref)
    scores = {'authentic': 0, 'manipulated': 0, 'misleading_context': 0}
    observations = []
    assessment = _dict(f.get('screening_assessment'))
    detector = _dict(_dict(f.get('raw_findings')).get('forensics_guard'))
    detector_ready = (_status(detector.get('execution_status')) == 'COMPLETED'
                      and detector.get('applicable') is True)
    detector_prediction = _status(detector.get('prediction'))
    if detector_ready and detector_prediction == 'ARTIFICIAL':
        points = round(100 * float(detector.get('raw_artificial_score') or 0))
        scores['manipulated'] = max(scores['manipulated'], points)
        observations.append({
            'source': 'forensics_guard', 'type': 'LOCAL_MODEL_ARTIFICIAL_PREDICTION',
            'manipulated': points,
            'raw_artificial_score': detector.get('raw_artificial_score'),
            'reliability': 'TESTED_DIRECTIONAL_SCREENING_NOT_VERIFICATION',
            'reason': 'Local model prediction at the published 0.50 operating point.',
        })
    elif detector_ready and detector_prediction == 'HUMAN':
        points = round(100 * float(detector.get('raw_human_score') or 0))
        scores['authentic'] = max(scores['authentic'], points)
        observations.append({
            'source': 'forensics_guard', 'type': 'LOCAL_MODEL_HUMAN_PREDICTION',
            'authentic': points,
            'raw_human_score': detector.get('raw_human_score'),
            'reliability': 'TESTED_DIRECTIONAL_SCREENING_NOT_AUTHENTICITY_EVIDENCE',
            'reason': 'Human prediction is non-verifying and requires independent clean coverage.',
        })
    families = sorted(set(str(item) for item in _list(assessment.get('finding_families')) if item))
    if _status(assessment.get('status')) == 'SUSPICIOUS_FINDINGS_DETECTED' and families:
        family_points = min(30, 10 * len(families))
        scores['manipulated'] += family_points
        observations.append({
            'source': 'forensics', 'type': 'SCREENING_FINDING_FAMILIES',
            'families': families, 'manipulated': family_points,
            'reliability': 'HEURISTIC_SCREENING_NOT_VERIFICATION',
        })
    if region_points:
        scores['manipulated'] += min(20, int(region_points))
        observations.append({
            'source': 'forensics_regions', 'type': 'APPLICABLE_LOCALIZED_FINDINGS',
            'manipulated': min(20, int(region_points)),
            'reliability': 'LOCALIZED_SCREENING_NOT_VERIFICATION',
        })
    for item in _list(c.get('contextual_observations')):
        item = _dict(item)
        kind = _status(item.get('type'))
        if kind == 'VISIBLE_AI_GENERATION_DISCLOSURE':
            scores['manipulated'] += 30
            observations.append({
                'source': 'visible_annotation', 'type': kind,
                'manipulated': 30,
                'reliability': 'UNAUTHENTICATED_CONTEXTUAL_OBSERVATION',
            })
        elif kind == 'VISIBLE_FACT_CHECK_ANNOTATION':
            scores['misleading_context'] += 15
            observations.append({
                'source': 'visible_annotation', 'type': kind,
                'misleading_context': 15,
                'reliability': 'UNAUTHENTICATED_CONTEXT_REQUIRES_SOURCE_VERIFICATION',
            })
    return {key: min(100, value) for key, value in scores.items()}, observations


def run_decision_engine(ingestor_output, provenance_output, forensics_output, crossref_output):
    """Return explainable data from four dictionaries, tolerating missing stages.

    Scores are preserved for inspection but never fused. Fixed, coarse evidence
    distributions express policy strength, not measured statistical probability.
    Claim counts and repeated sources do not independently add evidence weight.
    """
    agents = dict(zip(('ingestor', 'provenance', 'forensics', 'cross_reference'),
                      map(_dict, (ingestor_output, provenance_output, forensics_output, crossref_output))))
    i, p, f, c = agents.values()
    available = {name: _available(output) for name, output in agents.items()}
    c2pa = _dict(p.get('c2pa'))
    integrity = _dict(p.get('integrity_check'))
    mismatch = available['provenance'] and (integrity.get('hash_mismatch') is True or p.get('hash_matches_ingestor') is False)
    integrity_ok = available['provenance'] and not mismatch and (
        integrity.get('hash_mismatch') is False or p.get('hash_matches_ingestor') is True)
    cryptographically_valid = (available['provenance'] and c2pa.get('c2pa_present') is True
              and c2pa.get('c2pa_valid') is True
              and c2pa.get('applicable_verification') is True
              and c2pa.get('signature_valid') is True
              and c2pa.get('asset_binding_valid') is True
              and _status(c2pa.get('c2pa_status')) in {'C2PA_VERIFIED', 'C2PA_VALID_UNTRUSTED'}
              and _status(c2pa.get('verification_status')) in {'VALID', 'VALID_UNTRUSTED'})
    trusted_provenance = bool(
        cryptographically_valid and integrity_ok
        and c2pa.get('credential_trusted') is True
        and _status(c2pa.get('c2pa_status')) == 'C2PA_VERIFIED'
        and _status(c2pa.get('verification_status')) == 'VALID'
        and c2pa.get('generative_ai_declared') is not True
    )
    declared_generative = bool(
        cryptographically_valid and integrity_ok
        and c2pa.get('credential_trusted') is True
        and _status(c2pa.get('c2pa_status')) == 'C2PA_VERIFIED'
        and _status(c2pa.get('verification_status')) == 'VALID'
        and c2pa.get('generative_ai_declared') is True
    )
    c2pa_tampered = bool(
        available['provenance'] and c2pa.get('c2pa_present') is True
        and _status(c2pa.get('verification_status')) == 'INVALID'
        and _status(c2pa.get('execution_state')) != 'DID_NOT_COMPLETE'
    )
    c2pa_incomplete = bool(
        c2pa.get('c2pa_present') is True
        and (_status(c2pa.get('execution_state')) == 'DID_NOT_COMPLETE'
             or _status(c2pa.get('verification_status')) in {'FAILED', 'NOT_AVAILABLE'})
    )
    verdict = _status(f.get('media_authenticity') or f.get('classification'))
    detector = _dict(_dict(f.get('raw_findings')).get('forensics_guard'))
    detector_ready = bool(
        _status(detector.get('execution_status')) == 'COMPLETED'
        and detector.get('applicable') is True
    )
    detector_prediction = _status(detector.get('prediction')) if detector_ready else ''
    detector_artificial = bool(
        detector_prediction == 'ARTIFICIAL'
        and float(detector.get('raw_artificial_score') or 0) >= 0.5
    )
    detector_human = bool(
        detector_prediction == 'HUMAN'
        and float(detector.get('raw_human_score') or 0) >= 0.5
    )
    news_card_comparison = _dict(c.get('news_card_comparison'))
    publisher_card_verification = _dict(c.get('prothomalo_card_verification'))
    news_card_fields = _dict(c.get('news_card_fields'))
    news_card_applicable = news_card_fields.get('applicable') is True
    confirmed_news_card_alteration = bool(
        news_card_comparison.get('confirmed_alteration') is True
        and _status(news_card_comparison.get('status')) == 'CONFIRMED_ALTERED_NEWS_CARD'
    ) or bool(
        publisher_card_verification.get('confirmed_alteration') is True
        and _status(publisher_card_verification.get('status')) == 'SOURCE_VERIFIED_ALTERED_NEWS_CARD'
        and publisher_card_verification.get('source_url')
    )
    reviewed_news_card_original = bool(
        news_card_comparison.get('reviewed_original') is True
        and _status(news_card_comparison.get('status')) == 'REVIEWED_ORIGINAL_EXACT_MATCH'
    ) or bool(
        publisher_card_verification.get('verified_original') is True
        and _status(publisher_card_verification.get('status')) == 'SOURCE_VERIFIED_ORIGINAL_NEWS_CARD'
        and publisher_card_verification.get('source_url')
    )
    strong_manipulation = available['forensics'] and verdict in {
        'MANIPULATED', 'LIKELY_MANIPULATED', 'DEEPFAKE', 'AI_GENERATED'
    } and _confidence(f.get('confidence')) >= 85
    clean = available['forensics'] and verdict == 'AUTHENTIC'
    forensic_suspicious, forensic_clean = _forensic_evidence(f) if available['forensics'] else ([], [])

    # Use claim-level evidence, never aggregate debunked_count alone. Group
    # duplicate OCR claims and independent publishers before interpreting them.
    groups = {}
    for claim in _list(c.get('claim_results')) if available['cross_reference'] and _has_claims(c.get('claims_checked')) else []:
        claim = _dict(claim)
        key = re.sub(r'\W+', ' ', str(claim.get('claim') or '').lower()).strip()
        if not key or claim.get('is_fact_checkable') is False:
            continue
        group = groups.setdefault(key, {'support': set(), 'contradict': set(), 'verdicts': set(), 'confidence': 0})
        group['verdicts'].add(_status(claim.get('verdict')))
        group['confidence'] = max(group['confidence'], _confidence(claim.get('confidence')))
        for comparison in _list(claim.get('evidence_comparisons')):
            comparison = _dict(comparison)
            source = str(comparison.get('source') or '').lower().removeprefix('www.').strip()
            if comparison.get('trusted_domain') is not True or not source or not comparison.get('url'):
                continue
            direction = {'CORROBORATED': 'support', 'CONTRADICTED': 'contradict'}.get(_status(comparison.get('final_verdict')))
            if direction:
                group[direction].add(source)
    contradicted = [g for g in groups.values() if g['contradict'] and not g['support']
                   and g['verdicts'] <= {'DEBUNKED', 'CONTRADICTED'} and g['confidence'] >= 65]
    verified = [g for g in groups.values() if len(g['support']) >= 2 and not g['contradict']
                and g['verdicts'] == {'VERIFIED'} and g['confidence'] >= 65]
    context_conflict = any((g['support'] and g['contradict']) or 'CONFLICTING_EVIDENCE' in g['verdicts'] for g in groups.values())
    contradiction = bool(contradicted)
    strong_context = any(len(g['contradict']) >= 2 and g['confidence'] >= 75 for g in contradicted)
    supporting, negative, warnings = [], [], []
    publisher = _dict(c.get('publisher'))
    official_source_matches = [
        _dict(match) for match in _list(c.get('source_matches'))
        if _dict(match).get('source_type') == 'official_publisher_search'
        and _dict(match).get('final_verdict') == 'CORROBORATED'
        and _dict(match).get('source') == publisher.get('domain')
        and not _dict(match).get('entity_mismatches')
    ]
    visual_similarity = _dict(c.get('visual_similarity'))
    visual_matches = [_dict(match) for match in _list(visual_similarity.get('matches'))]
    verified_reference_matches = [
        match for match in visual_matches
        if _status(match.get('status')) in {'EXACT_HASH_MATCH', 'GEOMETRICALLY_VERIFIED_MATCH'}
        and _status(match.get('verification_status')) in {
            'VERIFIED_AUTHENTIC', 'SOURCE_VERIFIED_AUTHENTIC'
        }
        and bool(match.get('source_url')) and bool(match.get('publisher'))
    ]
    # A news card is a composite claim-bearing artifact.  Matching only its
    # photograph cannot authenticate altered or unreadable surrounding text.
    # Whole-card exact matches and completed text comparisons are handled by
    # the dedicated news-card policy below.
    verified_reference = bool(verified_reference_matches) and not news_card_applicable
    source_image_match = bool(visual_matches) or any(
        _dict(match).get('verdict') == 'NEAR_DUPLICATE_FOUND'
        for match in _list(c.get('image_matches'))
    )
    strong_source_corroboration = bool(publisher.get('detected') and official_source_matches)
    if trusted_provenance:
        supporting.append('C2PA signature, asset binding, trusted signer, and file integrity were validated.')
        if c2pa.get('generative_ai_declared') is True:
            warnings.append('The valid C2PA manifest declares generative/algorithmic media; provenance is valid but this is not evidence of a camera-original photograph.')
    elif cryptographically_valid:
        warnings.append('C2PA signature and asset binding are cryptographically valid, but signer trust is not established; no authenticity support was awarded.')
    elif c2pa_tampered:
        negative.append('An embedded C2PA manifest failed signature or asset-binding validation.')
    elif c2pa_incomplete:
        warnings.append('C2PA verification DID_NOT_COMPLETE: ' + str(c2pa.get('note') or 'reason unavailable'))
    elif not c2pa.get('c2pa_present'):
        warnings.append('No C2PA provenance metadata was found; absence is neutral.')
    if clean:
        supporting.append('Forensics reported no strong manipulation evidence; this is not independent proof of authenticity.')
    supporting.extend(f'Forensic signal: {item}' for item in forensic_suspicious)
    negative.extend(f'Forensic negative finding: {item}' for item in forensic_clean)
    if verified:
        supporting.append('Meaningful claims were corroborated by multiple trusted sources.')
    if strong_source_corroboration:
        supporting.append('An official publisher article independently corroborated the reconstructed headline.')
    if verified_reference:
        supporting.append('The uploaded image is exactly or geometrically linked to a human-reviewed source record.')
    if strong_manipulation:
        negative.append('Forensics explicitly classified manipulation with high confidence.')
    if contradiction:
        negative.append('Trusted-source evidence contradicts an extracted factual claim.')
    if mismatch:
        negative.append('Source hash differs from Ingestor: evidence may concern different file contents.')
    if context_conflict:
        warnings.append('Contextual evidence conflicts and requires review.')
    if not verified and not contradiction:
        warnings.append('Context remains unresolved; missing claims or search results establish neither truth nor falsity.')
    if cryptographically_valid:
        warnings.append('Valid C2PA supports provenance, not the truth of captions or factual claims, nor absence of declared edits.')
    if not integrity_ok:
        warnings.append('File integrity is unverified or mismatched.')
    for name, output in agents.items():
        if not available[name]:
            warnings.append(f'{name} did not complete; its evidence is unavailable.')
        for field in ('analysis_limitations', 'analysis_notes'):
            warnings.extend(str(note) for note in _list(output.get(field)))
    for name, module in _dict(f.get('raw_findings')).items():
        state = _status(_dict(module).get('module_status'))
        if state not in {'OK', 'COMPLETE'}:
            warnings.append(f'Forensics module {name}: {state or "UNKNOWN"}; no evidence inferred from unavailability.')
    for claim in _list(c.get('claim_results')):
        claim_status = _status(_dict(claim).get('verdict'))
        if claim_status in {'SEARCH_FAILED', 'UNVERIFIED', 'INSUFFICIENT_EVIDENCE'}:
            warnings.append(f'Claim verification: {claim_status}; no authenticity inference was made.')
    for name, state in _dict(c.get('modules')).items():
        normalized_state = _status(state)
        if normalized_state not in {'OK', 'COMPLETE'}:
            detail = ('not applicable' if normalized_state == 'NOT_APPLICABLE'
                      else 'missing coverage')
            warnings.append(f'Cross-reference module {name}: {state}; {detail} remains neutral.')
    hash_record = _dict(p.get('hash_lookup'))
    if hash_record.get('hash_match') is True:
        warnings.append('Hash lookup records are retained for review; the current lookup is a demo database and does not establish manipulation or context by itself.')

    region_points, region_contributions, screening_signals = (
        _region_evidence(f, whole_evidence_accepted=strong_manipulation)
        if available['forensics'] else (0, [], [])
    )
    support_scores, evidence_trace = _support_scores(
        trusted_provenance=trusted_provenance,
        verified_reference=verified_reference,
        strong_manipulation=strong_manipulation,
        declared_generative=declared_generative,
        contradiction=contradiction,
        context_conflict=context_conflict,
        region_points=region_points,
        confirmed_news_card_alteration=confirmed_news_card_alteration,
        reviewed_news_card_original=reviewed_news_card_original,
    )
    evidence_trace.extend(region_contributions)
    screening_support_scores, screening_observations = _screening_support(
        f, c, region_points=region_points
    )
    has_ai_disclosure = any(
        _status(_dict(item).get('type')) == 'VISIBLE_AI_GENERATION_DISCLOSURE'
        for item in _list(c.get('contextual_observations'))
    )
    screening_conflict = bool(
        (detector_human and has_ai_disclosure)
        or (detector_artificial and (trusted_provenance or verified_reference))
    )
    no_usable_evidence = not any(support_scores.values())
    category, confidence = 'Needs Review', 'Low'
    baseline_trigger = None
    reasons = []
    if not available['ingestor'] or i.get('ready_for_next_agent') is False or mismatch:
        baseline_trigger = 'INPUT_OR_CHAIN_OF_CUSTODY_UNAVAILABLE'
        reasons.append('Input processing or chain of custody is incomplete; the combined evidence requires review.')
    elif confirmed_news_card_alteration:
        category, confidence = 'Likely Manipulated', 'Medium'
        reasons.append(publisher_card_verification.get('reason') or
                       news_card_comparison.get('reason') or
                       'A reviewed original confirms that the news card was altered.')
    elif strong_manipulation or declared_generative:
        category = 'Likely Manipulated'
        confidence = 'Medium' if trusted_provenance or contradiction else 'High'
        reasons.append(negative[0] if negative else 'Strong manipulation evidence was detected.')
        if trusted_provenance:
            warnings.append('Verified provenance and strong forensic manipulation evidence conflict; inspect the signed edit history.')
    elif contradiction:
        category = 'Misleading Context'
        confidence = 'High' if strong_context and trusted_provenance and not context_conflict else 'Medium'
        reasons.append('Claim contradiction concerns context, not proof of pixel or audio manipulation.')
    elif context_conflict:
        baseline_trigger = 'CONFLICTING_CONTEXTUAL_EVIDENCE'
        reasons.append('Conflicting contextual evidence prevents a decisive combined category.')
    elif c2pa_tampered:
        baseline_trigger = 'CREDENTIAL_INTEGRITY_FAILURE'
        reasons.append('Content Credentials failed validation; this does not by itself establish pixel manipulation.')
    elif screening_conflict:
        baseline_trigger = 'CONFLICTING_PROVISIONAL_SCREENING_EVIDENCE'
        reasons.append('Directional model evidence conflicts with provenance, source linkage, or a visible AI disclosure; review is required.')
    elif trusted_provenance or verified_reference or reviewed_news_card_original:
        category = 'Likely Authentic'
        confidence = 'High' if trusted_provenance else 'Medium'
        reasons.append(
            supporting[0] if trusted_provenance
            else (publisher_card_verification.get('reason') or news_card_comparison.get('reason'))
            if reviewed_news_card_original
            else 'A reviewed source record independently links this image to its documented origin.'
        )
    elif strong_source_corroboration:
        # An official article can corroborate the displayed context, but it
        # cannot authenticate the uploaded bytes. Keep the combined verdict
        # reviewable unless provenance/forensics independently support media.
        baseline_trigger = 'CONTEXT_CORROBORATED_MEDIA_AUTHENTICITY_UNRESOLVED'
        reasons.append('The reconstructed headline is corroborated by the detected publisher, but media authenticity remains unresolved.')
    else:
        baseline_trigger = ('INCONCLUSIVE_SUSPICIOUS_FORENSICS' if forensic_suspicious
                            else 'NO_DECISIVE_PROVENANCE_FORENSIC_OR_CONTEXTUAL_EVIDENCE')
        if forensic_suspicious:
            reasons.append('Suspicious forensic signals were detected, but the available evidence is insufficient to establish manipulation.')
        else:
            reasons.append('Available evidence does not establish media authenticity or strong manipulation; unknown remains neutral.')

    # Preserve the strict/qualified result, then allow a separate practical
    # provisional assessment when coherent directional screening observations
    # exist. Missing provenance/search and clean checks never create support.
    qualified_category = category
    qualified_confidence = confidence
    safe_for_provisional = not (
        not available['ingestor'] or i.get('ready_for_next_agent') is False
        or mismatch or c2pa_tampered or context_conflict
    )
    module_execution = _dict(f.get('module_execution'))
    completed_image_checks = sum(
        1 for name, details in module_execution.items()
        if name != 'forensics_guard'
        and _status(_dict(details).get('status')) in {'OK', 'COMPLETE'}
    )
    finding_families = _list(_dict(f.get('screening_assessment')).get('finding_families'))
    independent_clean_coverage = bool(
        completed_image_checks >= 4 and not finding_families and not forensic_suspicious
    )
    if category == 'Needs Review' and safe_for_provisional:
        if screening_conflict:
            baseline_trigger = 'CONFLICTING_PROVISIONAL_SCREENING_EVIDENCE'
            reasons = ['Directional model, provenance, or visible-disclosure evidence conflicts; review is required.']
        elif detector_artificial:
            category, confidence = 'Likely Manipulated', 'Low'
            baseline_trigger = None
            reasons = [
                'The local image detector favors artificial content at its published operating point; '
                'this is a provisional screening result, not verification.'
            ]
        elif has_ai_disclosure:
            category, confidence = 'Likely Manipulated', 'Low'
            baseline_trigger = None
            reasons = [
                'A visible AI-generation disclosure directionally favors a synthetic-media assessment, '
                'but the annotation is unauthenticated; this is a provisional screening conclusion.'
            ]
        elif screening_support_scores['manipulated'] >= 20 and len(screening_observations) >= 1:
            category, confidence = 'Likely Manipulated', 'Low'
            baseline_trigger = None
            reasons = [
                'Multiple grouped, applicable screening observations favor manipulation, but no qualified '
                'verification evidence is available; this assessment is provisional.'
            ]
        elif detector_human and independent_clean_coverage and not news_card_applicable:
            category, confidence = 'Likely Authentic', 'Low'
            baseline_trigger = None
            reasons = [
                'The local image detector favors human imagery and multiple applicable forensic checks '
                'completed without qualified anomaly families; this is provisional and does not verify authenticity.'
            ]

    evidence_conflict = bool(
        context_conflict or screening_conflict or (trusted_provenance and strong_manipulation)
        or (support_scores['authentic'] and support_scores['manipulated'])
    )
    strictly_verified = bool(
        (category == 'Likely Authentic'
         and (trusted_provenance or verified_reference or reviewed_news_card_original))
        or (category == 'Likely Manipulated' and declared_generative)
        or confirmed_news_card_alteration
        or (category == 'Misleading Context' and strong_context)
    )
    strict_status = (
        'CONTRADICTED' if evidence_conflict else
        'VERIFIED' if strictly_verified else
        'PROVISIONAL' if category != 'Needs Review' else
        'INCONCLUSIVE'
    )
    strict_verification = {
        'status': strict_status,
        'qualified_category': qualified_category,
        'qualified_confidence': qualified_confidence,
        'reason': (
            'Qualified evidence conflicts and requires review.' if evidence_conflict else
            'The assessment is supported by qualifying provenance, source linkage, or independently verified evidence.' if strictly_verified else
            'The likely assessment is directional and screening-level; it is not independently verified.' if category != 'Needs Review' else
            'No qualifying evidence establishes a strict verification conclusion.'
        ),
    }
    if no_usable_evidence:
        warnings.append('No qualifying policy evidence was established; all independent support scores remain zero.')
    warnings.append('Support scores are independent policy points, not calibrated probabilities and do not sum to 100.')
    if detector_ready:
        warnings.append('Forensics Guard scores are uncalibrated directional model outputs; human predictions do not establish authenticity.')
    else:
        warnings.append('Forensics Guard did not complete; no model evidence was inferred from its absence.')
    log.info(
        'decision category=%s likelihood=%s baseline_trigger=%s evidence: '
        'provenance=%s manipulation=%s contradiction=%s context_conflict=%s '
        'forensic_verdict=%s forensic_confidence=%s claims=%s',
        category, support_scores, baseline_trigger, trusted_provenance,
        strong_manipulation, contradiction, context_conflict, verdict,
        f.get('confidence'), c.get('claims_checked'),
    )
    colors = {'Likely Authentic': 'green', 'Likely Manipulated': 'red', 'Misleading Context': 'orange', 'Needs Review': 'yellow'}
    media_assessment = {
        'status': ('LIKELY_MANIPULATED' if strong_manipulation or declared_generative or detector_artificial else
                   'CREDENTIAL_INTEGRITY_FAILURE' if c2pa_tampered else
                   'SUPPORTED_AUTHENTIC' if trusted_provenance or verified_reference else
                   'PROVISIONAL_HUMAN_SCREENING' if detector_human else
                   'NO_ANOMALY_DETECTED' if clean else 'INCONCLUSIVE'),
        'confidence': confidence if strong_manipulation or declared_generative or trusted_provenance or verified_reference else 'Low',
        'reason': ('An embedded C2PA manifest failed cryptographic validation.' if c2pa_tampered else
                   'Trusted Content Credentials declare generative media.' if declared_generative else
                   'High-confidence forensic manipulation evidence was found.' if strong_manipulation else
                   'The local image detector directionally favors artificial content; this is not verification.' if detector_artificial else
                   'Trusted C2PA provenance, asset binding, and file integrity support authenticity.' if trusted_provenance else
                   'A reviewed source record independently links this image to a documented origin.' if verified_reference else
                   'The local detector favors human imagery, which alone cannot establish authenticity.' if detector_human else
                   'Forensics found no strong anomaly, which is not proof of authenticity.' if clean else
                   'No decisive provenance or forensic evidence establishes media authenticity.'),
    }
    context_assessment = {
        'status': ('CONTRADICTED' if contradiction else 'CONFLICTING' if context_conflict else
                   'CORROBORATED' if verified or strong_source_corroboration else 'INSUFFICIENT_EVIDENCE'),
        'confidence': ('High' if strong_context else 'Medium' if contradiction or verified or strong_source_corroboration else 'Low'),
        'reason': ('Trusted evidence contradicts an extracted claim.' if contradiction else
                   'Available sources conflict.' if context_conflict else
                   'Extracted context was corroborated, independently of pixel authenticity.' if verified or strong_source_corroboration else
                   'No claim was verified or contradicted with sufficient trusted evidence.'),
    }
    screening_finding_count = len(forensic_suspicious) + len(screening_signals) + len(region_contributions)
    forensic_diagnostics = _list(f.get('diagnostic_observations'))
    contextual_observations = _list(c.get('contextual_observations'))
    for observation in contextual_observations:
        observation = _dict(observation)
        warnings.append(
            str(observation.get('text') or 'An unauthenticated visible annotation was observed.')
            + ' It is contextual only and provides no qualified authenticity or manipulation support.'
        )
    forensic_screening = {
        'status': ('SUSPICIOUS_FINDINGS_DETECTED' if screening_finding_count
                   else 'DIAGNOSTIC_OBSERVATIONS_ONLY' if forensic_diagnostics
                   else 'COMPLETED_WITH_NO_REPORTED_ANOMALY' if available['forensics']
                   else 'UNAVAILABLE'),
        'rule_strength': f.get('evidence_strength', 'NONE'),
        'screening_score': f.get('forensics_score'),
        'score_note': 'Heuristic screening score; not an authenticity probability.',
        'finding_count': screening_finding_count,
        'accepted_policy_evidence_count': len(evidence_trace),
        'diagnostic_observation_count': len(forensic_diagnostics),
        'reason': ('Screening anomalies remain visible even when they do not qualify as decision evidence.'
                   if screening_finding_count else
                   'Unqualified diagnostic observations were recorded without treating detector failures or confounded measurements as evidence.'
                   if forensic_diagnostics else
                   'Completed checks reported no anomaly; this does not establish authenticity.'),
    }
    genuine_contradictions = []
    if contradiction:
        genuine_contradictions.append('Trusted-source evidence contradicts an extracted factual claim.')
    if context_conflict:
        genuine_contradictions.append('Trusted contextual sources conflict with one another.')
    fields = {
        'ingestor': ('status', 'media_type', 'input_type', 'image_info', 'file_hash', 'source_file_hash', 'normalized_file_hash', 'normalized_file_path', 'ready_for_next_agent'),
        'provenance': ('status', 'c2pa', 'integrity_check', 'metadata_summary', 'provenance_confidence'),
        'forensics': ('status', 'media_authenticity', 'confidence', 'evidence_strength', 'forensics_score', 'evidence', 'all_flags'),
        'cross_reference': ('status', 'crossref_score', 'crossref_note', 'claims_checked', 'verified_count', 'debunked_count', 'modules', 'visual_similarity', 'ocr', 'claim_results', 'sources_used'),
    }
    forensic_modules = _dict(f.get('module_execution'))
    completed_forensic_modules = sum(
        1 for module in forensic_modules.values()
        if _status(_dict(module).get('status')) in {'OK', 'COMPLETE'}
    )
    evidence_coverage = {
        'agents_available': sum(available.values()),
        'agents_total': len(available),
        'forensic_modules_completed': completed_forensic_modules,
        'forensic_modules_reported': len(forensic_modules),
        'external_search_status': c.get('search_status', 'NOT_CHECKED'),
        'reference_linkage_checked': _dict(c.get('visual_similarity')).get('checked', False),
    }
    return {
        'category': category, 'confidence': confidence,
        'assessment_level': 'VERIFIED' if strict_status == 'VERIFIED' else
                            'PROVISIONAL' if category != 'Needs Review' else 'INCONCLUSIVE',
        'strict_verification_status': strict_verification,
        'screening_support_scores': screening_support_scores,
        'screening_support_note': 'Independent heuristic directional points; not calibrated probabilities and not verification evidence.',
        'supporting_screening_observations': screening_observations,
        'image_detector_evidence': _safe(detector),
        'news_card_comparison': _safe(news_card_comparison),
        'evidence_coverage': evidence_coverage,
        'evidence_support_scores': support_scores,
        # Compatibility alias: these are independent support points and are not
        # normalized. New consumers should use evidence_support_scores.
        'likelihood': support_scores.copy(),
        'display': {'label': category, 'color': colors[category]},
        'decision_reasons': reasons, 'reasons': reasons.copy(),
        'supporting_evidence': supporting, 'negative_evidence': negative,
        'warnings': list(dict.fromkeys(warnings)),
        'media_authenticity_assessment': media_assessment,
        'claim_context_assessment': context_assessment,
        'forensic_screening_assessment': forensic_screening,
        'completed_clean_checks': forensic_clean,
        'contradictions': genuine_contradictions,
        'contextual_observations': contextual_observations,
        'agent_summary': {name: {'available': available[name], **{key: _safe(output[key]) for key in fields[name] if key in output}} for name, output in agents.items()},
        'agent_outputs': _safe(agents),
        'decision_state': {**{name + '_available': value for name, value in available.items()},
                           'cryptographic_credential_valid': cryptographically_valid,
                           'credential_trusted': c2pa.get('credential_trusted') is True,
                           'strong_provenance_evidence': trusted_provenance,
                            'verified_source_linkage': verified_reference,
                           'c2pa_tampered_evidence': c2pa_tampered,
                           'c2pa_verification_incomplete': c2pa_incomplete,
                           'strong_manipulation_evidence': strong_manipulation,
                            'trusted_generative_declaration': declared_generative,
                           'image_detector_available': detector_ready,
                           'image_detector_prediction': detector.get('prediction'),
                           'image_detector_artificial': detector_artificial,
                           'image_detector_human': detector_human,
                           'independent_clean_image_coverage': independent_clean_coverage,
                           'provisional_screening_conflict': screening_conflict,
                           'news_card_fields_applicable': news_card_applicable,
                           'confirmed_news_card_alteration': confirmed_news_card_alteration,
                           'reviewed_news_card_original': reviewed_news_card_original,
                           'contextual_contradiction': contradiction, 'contextual_conflict': context_conflict,
                           'verified_context': bool(verified), 'integrity_valid': integrity_ok,
                           'official_source_corroboration': strong_source_corroboration,
                           'source_image_match': source_image_match,
                           'baseline_trigger': baseline_trigger,
                           'used_inconclusive_baseline': baseline_trigger is not None,
                           'used_no_evidence_default': no_usable_evidence,
                           'qualified_category': qualified_category,
                           'strict_verification_status': strict_status,
                           'evidence_contributions': evidence_trace,
                           'region_screening_signals': screening_signals},
        'accepted_evidence_contributions': evidence_trace,
        'non_decisive_screening_signals': screening_signals,
        'missing_evidence': list(dict.fromkeys(
            [warning for warning in warnings if any(token in warning.lower() for token in
             ('not checked', 'not configured', 'unavailable', 'did not complete', 'missing coverage',
              'no qualifying', 'no c2pa', 'unverified'))]
        )),
        'is_calibrated_probability': False,
        'likelihood_note': 'Independent policy evidence-support points; not calibrated probabilities and not required to sum to 100.',
        'ready_for_display': True,
    }
