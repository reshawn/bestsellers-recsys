import { useState } from 'react'

export default function ChatBookCard({ book }) {
  const [expanded, setExpanded] = useState(false)

  const subtitle = [book.first_author, book.year, book.first_list_appearance && `Became a bestseller on ${book.first_list_appearance}`].filter(Boolean).join(' · ')
  const tags = [
    ...new Set([book.category, book.cat8_single, book.cat100_single].filter(Boolean)),
  ]
  const moods =
    book.mood_weights && typeof book.mood_weights === 'object'
      ? Object.entries(book.mood_weights)
          .filter(([, weight]) => typeof weight === 'number' && weight > 0)
          .sort((a, b) => b[1] - a[1])
      : []

  return (
    <article className={`chat-book-card ${expanded ? 'expanded' : ''}`}>
      <button
        type="button"
        className="chat-book-toggle"
        aria-expanded={expanded}
        onClick={() => setExpanded((prev) => !prev)}
      >
        <div className="chat-book-main">
          <div className="chat-book-title">{book.title}</div>
          {subtitle && <div className="chat-book-meta">{subtitle}</div>}
        </div>
        <span className="chat-book-caret" aria-hidden="true">
          {expanded ? 'Hide details' : 'Details'}
        </span>
      </button>

      {expanded && (
        <div className="chat-book-details">
          {tags.length > 0 && (
            <div className="mood-pills">
              {tags.map((tag) => (
                <span key={tag} className="pill">
                  {tag}
                </span>
              ))}
            </div>
          )}
          {book.description && (
            <div>
              <div className="detail-field-label">Description</div>
              <div className="detail-field-value">{book.description}</div>
            </div>
          )}
          {moods.length > 0 && (
            <div>
              <div className="detail-field-label">Moods</div>
              <div className="mood-pills">
                {moods.map(([mood, weight]) => (
                  <span
                    key={mood}
                    className="pill"
                    title={`${mood}: ${weight.toFixed(2)}`}
                  >
                    {mood}
                  </span>
                ))}
              </div>
            </div>
          )}
          <div className="chat-book-grid">
            {book.perceived_pace && (
              <div>
                <div className="detail-field-label">Perceived pace</div>
                <div className="detail-field-value">{book.perceived_pace}</div>
              </div>
            )}
            {book.plot_pace && (
              <div>
                <div className="detail-field-label">Plot pace</div>
                <div className="detail-field-value">{book.plot_pace}</div>
              </div>
            )}
            {typeof book.valence === 'number' && (
              <div>
                <div className="detail-field-label">Valence</div>
                <div className="detail-field-value">{book.valence.toFixed(2)}</div>
              </div>
            )}
            {typeof book.arousal === 'number' && (
              <div>
                <div className="detail-field-label">Arousal</div>
                <div className="detail-field-value">{book.arousal.toFixed(2)}</div>
              </div>
            )}
          </div>
          {book.writing_style && (
            <div>
              <div className="detail-field-label">Writing style</div>
              <div className="detail-field-value">{book.writing_style}</div>
            </div>
          )}
          {book.author_experience && (
            <div>
              <div className="detail-field-label">Author style</div>
              <div className="detail-field-value">{book.author_experience}</div>
            </div>
          )}
        </div>
      )}
    </article>
  )
}