const HIDDEN_KEYS = new Set([
  'hpl_index',
  'title',
  'first_author',
  'category',
  'cat8_single',
  'first_list_appearance',
  'perceived_pace',
  'plot_pace',
  'valence',
  'arousal',
  'mood_weights',
  'mood_weights_json',
  'cat8_multi_json',
  'cat100_multi_json',
  'perceived_pace_ord',
  'plot_pace_ord',

])

const SUMMARY_KEYS = ['description', 'summary', 'blurb', 'overview']

function formatLabel(key) {
  return key
    .replace(/_list$/, '')
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase())
}

function formatValue(value) {
  if (value === null || value === undefined || value === '') return null
  if (Array.isArray(value)) {
    const cleaned = value.filter((item) => item !== null && item !== undefined && item !== '')
    return cleaned.length > 0 ? cleaned.join(', ') : null
  }
  if (typeof value === 'object') {
    const entries = Object.entries(value)
    return entries.length > 0
      ? entries.map(([k, v]) => `${k}: ${typeof v === 'number' ? v.toFixed(2) : v}`).join(', ')
      : null
  }
  if (typeof value === 'number') {
    return Number.isInteger(value) ? String(value) : value.toFixed(3)
  }
  return String(value)
}

export default function BookDetailCard({ book, loading, error }) {
  if (loading) {
    return (
      <div className="detail-status" role="status">
        Loading book details…
      </div>
    )
  }

  if (error) {
    return (
      <div className="detail-status detail-error" role="alert">
        Could not load book details: {error}
      </div>
    )
  }

  if (!book) return null

  const summaryKey = SUMMARY_KEYS.find((k) => book[k])
  const summaryText = summaryKey ? book[summaryKey] : null

  const moodEntries =
    book.mood_weights && typeof book.mood_weights === 'object'
      ? Object.entries(book.mood_weights).sort((a, b) => b[1] - a[1])
      : []

  const remainingFields = Object.entries(book)
    .filter(([key]) => !HIDDEN_KEYS.has(key) && key !== summaryKey)
    .map(([key, value]) => ({ key, label: formatLabel(key), text: formatValue(value) }))
    .filter((entry) => entry.text !== null)

  return (
    <div className="detail-card" data-testid="book-detail-card">
      <div className="detail-header">
        <div>
          <h3>{book.title}</h3>
          <div className="detail-subtitle">
            {[book.first_author, book.category, book.cat8_single, book.first_list_appearance && `Became a bestseller on ${book.first_list_appearance}`].filter(Boolean).join(' · ')}
          </div>
        </div>
        {moodEntries.length > 0 && (
          <div className="mood-pills" aria-label="Mood weights">
            {moodEntries.map(([mood, score]) => (
              <span key={mood} className="pill">
                {mood} ({score.toFixed(2)})
              </span>
            ))}
          </div>
        )}
      </div>

      {summaryText && <p className="detail-summary">{summaryText}</p>}

      {remainingFields.length > 0 && (
        <div className="detail-grid">
          {remainingFields.map(({ key, label, text }) => (
            <div key={key}>
              <div className="detail-field-label">{label}</div>
              <div className="detail-field-value">{text}</div>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
