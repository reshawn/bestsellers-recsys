import { Link } from 'react-router-dom'
import { LINKS } from '../config/links.js'

export default function ChatPage() {
  return (
    <main className="chat-placeholder">
      <section className="chat-placeholder-card" aria-labelledby="chat-heading">
        <h1 id="chat-heading">Bestsellers Recommender</h1>
        <p>
          Full-screen conversational book recommender coming next. Explore the full
          catalog in the meantime.
        </p>
        <div className="chat-placeholder-actions">
          <Link to={LINKS.tableRoute} className="btn btn-primary">
            Explore Catalog
          </Link>
        </div>
      </section>
    </main>
  )
}
