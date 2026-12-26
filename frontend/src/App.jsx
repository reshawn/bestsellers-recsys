import { BrowserRouter, Route, Routes } from 'react-router-dom'
import TopNav from './components/TopNav.jsx'
import ChatPage from './pages/ChatPage.jsx'
import TablePage from './pages/TablePage.jsx'
import { LINKS } from './config/links.js'

export default function App() {
  return (
    <BrowserRouter>
      <div className="app-shell">
        <TopNav />
        <Routes>
          <Route path="/" element={<ChatPage />} />
          <Route path={LINKS.tableRoute} element={<TablePage />} />
        </Routes>
      </div>
    </BrowserRouter>
  )
}
