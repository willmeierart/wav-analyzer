import type { EmbeddingReport } from "@wav-analyzer/shared";
import { Collapsible } from "../Collapsible";
import { MiniBars } from "../previews";

interface EmbeddingReportViewProps {
  embeddings: EmbeddingReport;
  /** When the track is a reference, drop the good/bad pole coloring so the
   *  contrastive descriptors read as neutral leanings, never judgments. */
  isReference?: boolean;
}

/**
 * CLAP learned-perception read: contrastive "vibe" descriptors (each an
 * antonym-prompt margin) plus genre guesses, rendered as tasteful tags. These
 * are suggestions from a contrastive model — labeled honestly, never verdicts.
 */
export function EmbeddingReportView({
  embeddings,
  isReference = false,
}: EmbeddingReportViewProps) {
  const { descriptors, genre } = embeddings;
  const ranked = [...genre.ranked].sort((a, b) => b.similarity - a.similarity);

  const topGenre = ranked[0]?.prompt;
  const topDescriptor = descriptors[0]?.leaning;
  const overview = (
    <>
      <b>{topGenre ?? "learned vibe"}</b>
      {topDescriptor ? ` · ${topDescriptor}` : ""}
    </>
  );

  // Collapsed preview: top genre-similarity bars (the closest match accented).
  const maxSim = Math.max(...ranked.map((g) => g.similarity), 0.0001);
  const preview =
    ranked.length > 0 ? (
      <MiniBars
        items={ranked.slice(0, 8).map((g) => ({
          value: Math.max(0, Math.min(1, g.similarity / maxSim)),
          color: g.id === genre.suggestedTargetId ? "var(--accent)" : "var(--text-faint)",
          title: `${g.prompt}: ${g.similarity.toFixed(2)}`,
        }))}
      />
    ) : undefined;

  return (
    <Collapsible
      variant="panel"
      title="Learned perception"
      overview={overview}
      preview={preview}
      meta={<span className="chip">{embeddings.model}</span>}
      storageKey="deep-embeddings"
    >
      {descriptors.length > 0 && (
        <>
          <div className="section-subtitle" style={{ marginTop: 4 }}>
            Contrastive descriptors
          </div>
          <div className="embed-descriptors">
            {descriptors.map((d) => {
              const positive = d.score >= 0;
              const mag = Math.min(1, Math.abs(d.score) / 0.25);
              const confPct = Math.round(d.confidence * 100);
              // CLAP gives a per-descriptor confidence. Below the midpoint of
              // that 0..1 confidence the lean is too weak to state as a fact, so
              // we present it as "borderline" and dim it. (Confidence midpoint —
              // not an invented quality threshold for the descriptor value.)
              const borderline = d.confidence < 0.5;
              // Pole coloring implies "+ is good" — drop it for references and
              // for borderline reads so neither registers as a verdict.
              const poleColor =
                isReference || borderline
                  ? "var(--text-dim)"
                  : positive
                    ? "var(--good)"
                    : "var(--warn)";
              return (
                <div
                  className="embed-desc"
                  key={d.id}
                  title={`confidence ${confPct}%`}
                  style={{ opacity: 0.55 + 0.45 * Math.min(1, Math.max(0, d.confidence)) }}
                >
                  <div className="embed-desc-head">
                    <span className="embed-desc-id">{d.id}</span>
                    <span className="embed-desc-margin" style={{ color: poleColor }}>
                      {positive ? "+" : ""}
                      {d.score.toFixed(3)}
                    </span>
                  </div>
                  <div className="embed-desc-leaning">
                    {d.leaning}
                    {borderline && (
                      <span className="muted" style={{ marginLeft: 6 }}>
                        · borderline
                      </span>
                    )}
                  </div>
                  <div className="embed-meter" aria-hidden>
                    <span className="embed-meter-mid" />
                    <span
                      className="embed-meter-fill"
                      style={{
                        width: `${mag * 50}%`,
                        left: positive ? "50%" : undefined,
                        right: positive ? undefined : "50%",
                        background: poleColor,
                      }}
                    />
                  </div>
                  <div className="cohesion-conf">confidence {confPct}%</div>
                </div>
              );
            })}
          </div>
        </>
      )}

      {ranked.length > 0 && (
        <>
          <div className="section-subtitle">
            Genre guesses
            <span className="muted" style={{ marginLeft: 8, textTransform: "none", letterSpacing: 0 }}>
              top match {Math.round(genre.confidence * 100)}% conf.
            </span>
          </div>
          <div className="chips">
            {ranked.map((g, i) => (
              <span
                className={`chip ${g.id === genre.suggestedTargetId ? "accent" : ""}`}
                key={g.id}
                title={`${g.prompt} · similarity ${g.similarity.toFixed(3)}`}
              >
                {i === 0 && "★ "}
                {g.prompt}
                <b style={{ marginLeft: 6, opacity: 0.7 }}>{g.similarity.toFixed(2)}</b>
              </span>
            ))}
          </div>
        </>
      )}
    </Collapsible>
  );
}
