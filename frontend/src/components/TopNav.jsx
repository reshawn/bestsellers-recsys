import { Link, useLocation } from 'react-router-dom'
import { LINKS } from '../config/links.js'

export default function TopNav() {
  const { pathname } = useLocation()

  return (
    <header className="top-nav">
      <div className="top-nav-links">
        <Link to="/" className="top-nav-brand">
          Bestsellers
        </Link>
        <nav aria-label="Primary" className="top-nav-links">
          <Link
            to="/"
            className={`top-nav-link ${pathname === '/' ? 'active' : ''}`}
          >
            Chat
          </Link>
          <Link
            to={LINKS.tableRoute}
            className={`top-nav-link ${pathname === LINKS.tableRoute ? 'active' : ''}`}
          >
            Catalog
          </Link>
        </nav>
      </div>

      {/* Unobtrusive Auth status slot (wired in Prompt 5) */}
      <div className="auth-slot" data-testid="auth-slot" aria-label="Account status">
        Guest
      </div>
    </header>
  )
}
