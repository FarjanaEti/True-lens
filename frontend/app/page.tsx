"use client";

import { ChangeEvent, DragEvent, useEffect, useRef, useState } from "react";

type Json = Record<string, unknown>;
const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000";
const IMAGE_TYPES = ["image/jpeg", "image/png", "image/webp", "image/bmp", "image/gif"];
const AGENTS = [
  ["ingestor", "Ingestor"], ["provenance", "Provenance Agent"],
  ["forensics", "Forensics Agent"], ["cross_reference", "Cross-Reference Agent"],
] as const;

function asRecord(value: unknown): Json { return value && typeof value === "object" && !Array.isArray(value) ? value as Json : {}; }
function asList(value: unknown): unknown[] { return Array.isArray(value) ? value : []; }
function text(value: unknown): string { return typeof value === "string" || typeof value === "number" ? String(value) : "Not available"; }
function pretty(value: string): string { return value.replaceAll("_", " ").replace(/\b\w/g, (c) => c.toUpperCase()); }
function colorFor(category: unknown): string {
  const v = String(category).toLowerCase();
  if (v.includes("authentic")) return "good";
  if (v.includes("manipulated")) return "risk";
  if (v.includes("misleading")) return "context";
  return "review";
}

export default function Home() {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [result, setResult] = useState<Json | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const input = useRef<HTMLInputElement>(null);

  useEffect(() => () => { if (preview) URL.revokeObjectURL(preview); }, [preview]);
  function select(candidate?: File) {
    setError(null); setResult(null);
    if (!candidate) return;
    if (!IMAGE_TYPES.includes(candidate.type)) { setFile(null); setPreview(null); setError("Choose a JPEG, PNG, WebP, BMP, or GIF image."); return; }
    if (candidate.size > 50 * 1024 * 1024) { setFile(null); setPreview(null); setError("Images must be 50 MB or smaller."); return; }
    if (preview) URL.revokeObjectURL(preview);
    setFile(candidate); setPreview(URL.createObjectURL(candidate));
  }
  function reset() { if (preview) URL.revokeObjectURL(preview); setFile(null); setPreview(null); setResult(null); setError(null); if (input.current) input.current.value = ""; }
  async function analyze() {
    if (!file) return;
    setLoading(true); setError(null); setResult(null);
    try {
      const form = new FormData(); form.append("file", file);
      const response = await fetch(`${API_URL}/api/analyze-image`, { method: "POST", body: form });
      const body: unknown = await response.json().catch(() => null);
      if (!response.ok) throw new Error(text(asRecord(body).detail) === "Not available" ? `Request failed (${response.status})` : text(asRecord(body).detail));
      if (!body || typeof body !== "object") throw new Error("The API returned an invalid response.");
      setResult(body as Json);
    } catch (cause) { setError(cause instanceof Error ? cause.message : "Could not reach the TrueLens API."); }
    finally { setLoading(false); }
  }
  const decision = asRecord(result?.final_decision);
  const supportScores = asRecord(decision.evidence_support_scores ?? decision.likelihood);
  const screeningSupport = asRecord(decision.screening_support_scores);
  const strictVerification = asRecord(decision.strict_verification_status);
  const evidenceCoverage = asRecord(decision.evidence_coverage);
  const decisionState = asRecord(decision.decision_state);
  const acceptedContributions = asList(decision.accepted_evidence_contributions ?? decisionState.evidence_contributions).map(asRecord);
  const screeningSignals = asList(decision.non_decisive_screening_signals ?? decisionState.region_screening_signals).map(asRecord);
  const missingEvidence = asList(decision.missing_evidence).filter((item): item is string => typeof item === "string");
  const mediaAssessment = asRecord(decision.media_authenticity_assessment);
  const contextAssessment = asRecord(decision.claim_context_assessment);
  const forensicScreening = asRecord(decision.forensic_screening_assessment);
  const imageDetector = asRecord(decision.image_detector_evidence);
  const contextualObservations = asList(decision.contextual_observations).map(asRecord);
  const agents = asRecord(result?.agents);
  const forensics = asRecord(agents.forensics);
  const forensicFindings = asRecord(forensics.raw_findings);
  const crossref = asRecord(agents.cross_reference);
  const ocr = asRecord(crossref.ocr);
  const claims = asList(crossref.claim_results).map(asRecord);
  const structuredSources = asList(crossref.sources).map(asRecord);
  const sourceResults = asList(crossref.source_results).map(asRecord);
  const sourceDomains = asList(crossref.sources_used).filter((item): item is string => typeof item === "string");
  const sources = structuredSources.length ? structuredSources : sourceResults;
  const regionAnalysis = asRecord(crossref.photographic_regions ?? forensicFindings.photographic_regions);
  const photographicRegions = asList(regionAnalysis.regions).map(asRecord);
  const regionReferenceMatches = asList(crossref.region_reference_matches).map(asRecord);
  const evidence = (name: string) => asList(decision[name]).filter((item): item is string => typeof item === "string");
  return <main>
    <header><a className="brand" href="#top"><span>◈</span> TrueLens</a><p>AI-powered media verification</p><div className="local">● Local analysis</div></header>
    <section id="top" className="hero"><div><p className="eyebrow">EVIDENCE, NOT ASSUMPTIONS</p><h1>See beyond<br />the image.</h1><p className="lede">TrueLens examines image evidence across ingestion, provenance, forensics, and cross-reference stages—then presents the combined decision transparently.</p></div><aside><span className="orbit">◌</span><p>Four evidence stages</p><strong>One reviewable decision</strong></aside></section>
    <section className="upload-card" onDragOver={(e: DragEvent) => e.preventDefault()} onDrop={(e: DragEvent) => { e.preventDefault(); select(e.dataTransfer.files[0]); }}>
      <div className="section-title"><div><p className="eyebrow">IMAGE ANALYSIS</p><h2>Upload an image to review</h2></div>{file && <button className="quiet" onClick={reset}>Reset</button>}</div>
      {!file ? <button className="dropzone" onClick={() => input.current?.click()}><span className="upload-mark">↑</span><strong>Drop an image here, or browse files</strong><small>JPEG, PNG, WebP, BMP, or GIF · maximum 50 MB</small></button> : <div className="selected"><img src={preview ?? ""} alt="Selected image preview" /><div><strong>{file.name}</strong><p>{(file.size / 1024 / 1024).toFixed(2)} MB · ready for analysis</p><button className="quiet" onClick={() => input.current?.click()}>Choose another</button></div></div>}
      <input ref={input} type="file" accept={IMAGE_TYPES.join(",")} hidden onChange={(e: ChangeEvent<HTMLInputElement>) => select(e.target.files?.[0])} />
      {error && <p className="error" role="alert">{error}</p>}
      <button className="analyze" disabled={!file || loading} onClick={analyze}>{loading ? "Analyzing evidence…" : "Analyze image"}<span>→</span></button>
      {loading && <p className="processing">Running the existing verification stages. This can take a moment.</p>}
    </section>
    {result && <section className="results" aria-live="polite"><div className="section-title"><div><p className="eyebrow">ANALYSIS RESULT</p><h2>Decision Engine output</h2></div><span className="timestamp">{text(result.processed_at)}</span></div>
      <article className={`verdict ${colorFor(decision.category)}`}><div><p className="eyebrow">PRACTICAL LIKELY ASSESSMENT</p><h2>{text(decision.category)}</h2><p className="confidence">Assessment confidence: <strong>{text(decision.confidence)}</strong> · {text(decision.assessment_level)}</p><p><strong>Strict verification:</strong> {text(strictVerification.status)}</p><small>{text(strictVerification.reason)}</small></div><div className="distribution">{Object.entries(supportScores).map(([name, value]) => <div key={name}><div><span>{pretty(name)} qualified support</span><strong>{text(value)} / 100</strong></div><i><b style={{ width: `${Math.max(0, Math.min(100, Number(value) || 0))}%` }} /></i></div>)}</div></article>
      {!!Object.keys(screeningSupport).length && <article className="evidence"><h3>Heuristic relative screening support</h3><p>Directional screening points only; not calibrated probabilities or verification evidence.</p><div className="distribution">{Object.entries(screeningSupport).map(([name, value]) => <div key={name}><div><span>{pretty(name)}</span><strong>{text(value)} / 100</strong></div><i><b style={{ width: `${Math.max(0, Math.min(100, Number(value) || 0))}%` }} /></i></div>)}</div><small>Coverage: {text(evidenceCoverage.agents_available)} / {text(evidenceCoverage.agents_total)} agents · {text(evidenceCoverage.forensic_modules_completed)} / {text(evidenceCoverage.forensic_modules_reported)} reported forensic modules completed</small></article>}
      <div className="evidence-grid"><Assessment title="Media authenticity" value={mediaAssessment} /><Assessment title="Forensic screening" value={forensicScreening} /><Assessment title="Claim & context" value={contextAssessment} /></div>
      {!!Object.keys(imageDetector).length && <article className="evidence"><h3>Local image detector</h3><p><strong>{pretty(text(imageDetector.prediction))}</strong> · {text(imageDetector.execution_status)}</p><p>Raw artificial score: {typeof imageDetector.raw_artificial_score === "number" ? imageDetector.raw_artificial_score.toFixed(6) : "Not available"}</p><p>Raw human score: {typeof imageDetector.raw_human_score === "number" ? imageDetector.raw_human_score.toFixed(6) : "Not available"}</p><small>Applicability: {text(imageDetector.applicable)} · threshold: {text(imageDetector.threshold)} · directional screening only, not verification</small>{typeof imageDetector.error === "string" && <p>{imageDetector.error}</p>}</article>}
      <div className="evidence-grid"><Evidence title="Reasons" items={evidence("decision_reasons")} /><Evidence title="Missing evidence" items={missingEvidence} /><Evidence title="Genuine contradictions" items={evidence("contradictions")} /><Evidence title="Completed clean checks" items={evidence("completed_clean_checks")} /><Evidence title="Warnings & limits" items={evidence("warnings")} /></div>
      <div className="evidence-grid"><Contributions title="Accepted evidence contributions" items={acceptedContributions} /><Contributions title="Non-decisive screening signals" items={screeningSignals} /></div>
      {!!contextualObservations.length && <article className="evidence"><h3>Unauthenticated visible annotations</h3><ul>{contextualObservations.map((item, index) => <li key={index}><strong>{pretty(text(item.type))}</strong><p>{text(item.text)}</p><small>{text(item.status)} · contextual observation only; no qualified policy support</small></li>)}</ul></article>}
      {(typeof ocr.reconstructed_headline === "string" || typeof ocr.text === "string") && <article className="evidence"><h3>Extracted text</h3>{typeof ocr.reconstructed_headline === "string" && ocr.reconstructed_headline.length > 0 && <p><strong>Headline:</strong> {ocr.reconstructed_headline}</p>}<p>{text(ocr.text)}</p><small>OCR status: {text(ocr.status)} · quality: {text(ocr.quality_score)}</small></article>}
      {!!claims.length && <article className="evidence"><h3>Checked claims</h3><ul>{claims.map((claim, index) => <li key={index}><strong>{text(claim.verdict)}</strong>: {text(claim.claim ?? claim.text)}</li>)}</ul></article>}
      {(!!sources.length || !!sourceDomains.length) && <article className="evidence"><h3>Sources</h3><ul>{sources.map((source, index) => <li key={`source-${index}`}>{typeof source.url === "string" ? <a href={source.url} target="_blank" rel="noreferrer">{text(source.title ?? source.publisher ?? source.domain ?? source.url)}</a> : text(source.title ?? source.publisher ?? source.domain)}{typeof source.domain === "string" && <small> · {source.domain}</small>}{typeof source.final_verdict === "string" && <small> · {pretty(source.final_verdict)}</small>}{typeof source.snippet === "string" && source.snippet.length > 0 && <p>{source.snippet}</p>}</li>)}{sourceDomains.filter((domain) => !sources.some((source) => source.domain === domain)).map((domain) => <li key={`domain-${domain}`}>{domain}</li>)}</ul></article>}
      {(!!photographicRegions.length || typeof crossref.visual_similarity === "object") && <RegionEvidence regions={photographicRegions} matches={regionReferenceMatches} wholeMatch={asRecord(crossref.visual_similarity)} />}
      <div className="agent-section"><div className="section-title"><div><p className="eyebrow">EVIDENCE STAGES</p><h2>Agent execution coverage</h2></div><p className="note">Completed execution is not the same as successful verification. Skipped and unavailable modules remain neutral.</p></div><div className="agents">{AGENTS.map(([key, label]) => <AgentCard key={key} name={label} output={asRecord(agents[key])} />)}</div></div>
    </section>}
  </main>;
}
function Evidence({ title, items }: { title: string; items: string[] }) { return <article className="evidence"><h3>{title}</h3>{items.length ? <ul>{items.map((item, index) => <li key={index}>{item}</li>)}</ul> : <p>No {title.toLowerCase()} were returned.</p>}</article>; }
function Contributions({ title, items }: { title: string; items: Json[] }) { return <article className="evidence"><h3>{title}</h3>{items.length ? <ul>{items.map((item, index) => <li key={index}><strong>{text(item.source ?? item.signal ?? item.family)}</strong>{typeof item.region_id === "string" && <> · {item.region_id}</>}{Array.isArray(item.coordinates) && <> · [{item.coordinates.map(text).join(", ")}]</>}<p>{text(item.reason)}</p><small>{Object.entries(item).filter(([key, value]) => ["authentic", "manipulated", "misleading_context"].includes(key) && typeof value === "number").map(([key, value]) => `${pretty(key)} +${value}`).join(" · ") || "No policy points accepted"}</small></li>)}</ul> : <p>None. Absence of accepted evidence does not establish authenticity.</p>}</article>; }
function Assessment({ title, value }: { title: string; value: Json }) { const qualifier = value.confidence ?? value.rule_strength; return <article className="evidence"><h3>{title}</h3><p><strong>{text(value.status)}</strong>{qualifier !== undefined && <> · {text(qualifier)}</>}</p><p>{text(value.reason)}</p>{value.screening_score !== undefined && <small>Screening score: {text(value.screening_score)} · not an authenticity probability</small>}</article>; }
function RegionEvidence({ regions, matches, wholeMatch }: { regions: Json[]; matches: Json[]; wholeMatch: Json }) { return <article className="evidence"><h3>Photographic regions & reference linkage</h3><p><strong>Whole-image reference status:</strong> {text(wholeMatch.verdict)}{typeof wholeMatch.reason === "string" && <small> · {wholeMatch.reason}</small>}</p>{regions.length ? <ul>{regions.map((region, index) => { const regionId = text(region.region_id); const box = asList(region.bounding_box).map(text).join(", "); const regionMatch = matches.find((item) => item.region_id === region.region_id); const findings = asRecord(region.forensic_findings); const skipped = asList(region.skipped_forensic_modules).map(asRecord); return <li key={`${regionId}-${index}`}><strong>{regionId}: {pretty(text(region.region_classification))}</strong><small> · box [{box}] · detection confidence {text(region.classification_confidence)} (not manipulation confidence)</small><p>Analysis status: {text(region.analysis_status)}</p><p>Module applicability: {Object.entries(findings).map(([name, value]) => `${pretty(name)} (${text(asRecord(value).module_status)})`).join(", ") || "No applicable modules"}</p>{skipped.map((item, skippedIndex) => <p key={skippedIndex}>Skipped: {pretty(text(item.module))} · {text(item.reason)}</p>)}<p>Reference status: {text(regionMatch?.verdict ?? "NOT_CHECKED")}</p>{asList(regionMatch?.matches).map(asRecord).map((match, matchIndex) => <p key={matchIndex}>{typeof match.source_url === "string" ? <a href={match.source_url} target="_blank" rel="noreferrer">{text(match.publisher ?? match.reference_id ?? match.source_url)}</a> : text(match.reference_id)} · {text(match.status)} · {text(match.method)}</p>)}</li>; })}</ul> : <p>No valid photographic region was detected.</p>}<small>Visual linkage does not establish authenticity or correct context. Local references are not an internet-wide reverse-image search.</small></article>; }
function AgentCard({ name, output }: { name: string; output: Json }) { const entries = Object.entries(output).filter(([key, value]) => !["raw_findings", "explainability", "claim_results"].includes(key) && (typeof value === "string" || typeof value === "number" || typeof value === "boolean")); return <article className="agent"><div><h3>{name}</h3><span className={String(output.status).toLowerCase() === "error" ? "bad-status" : "status"}>{text(output.status)}</span></div>{entries.length ? <dl>{entries.slice(0, 5).map(([key, value]) => <div key={key}><dt>{pretty(key)}</dt><dd>{text(value)}</dd></div>)}</dl> : <p>No summary fields returned.</p>}<details><summary>View raw output</summary><pre>{JSON.stringify(output, null, 2)}</pre></details></article>; }
