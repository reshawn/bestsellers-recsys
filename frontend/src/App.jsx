// this first version below is the original structure. but the router unmounts components when used to navigate.
// so when chat page turns to catalog page, it gets unmounted, message state gets reset.
// loading history isnt ideal for context, so persisting within a single session only is the ideal.
// the second version below, checks the location path, and conditionally changes the visibility of the chat page.
// so router only changes the url, other logic makes the constantly present chat visible. 
// so messages persist. its just a bit weird and not the cleanest routing, but it works.



// import { BrowserRouter, Route, Routes } from 'react-router-dom'
// import TopNav from './components/TopNav.jsx'
// import { AuthProvider } from './context/AuthContext.jsx'
// import ChatPage from './pages/ChatPage.jsx'
// import TablePage from './pages/TablePage.jsx'
// import { LINKS } from './config/links.js'

// export default function App() {
//   return (
//     <AuthProvider>
//       <BrowserRouter>
//         <div className="app-shell">
//           <TopNav />
//           <Routes>
//             <Route path="/" element={<ChatPage />} />
//             <Route path={LINKS.tableRoute} element={<TablePage />} />
//           </Routes>
//         </div>
//       </BrowserRouter>
//     </AuthProvider>
//   )
// }


import { useEffect } from "react";
import { BrowserRouter, Route, Routes, useLocation } from 'react-router-dom'
import TopNav from './components/TopNav.jsx'
import { AuthProvider } from './context/AuthContext.jsx'
import ChatPage from './pages/ChatPage.jsx'
import TablePage from './pages/TablePage.jsx'
import { LINKS } from './config/links.js'
import { API_BASE_URL } from './config/api.js'

function AppLayout() {
  const { pathname } = useLocation()
  const isChatRoute = pathname === '/'
  // to wake up the backend in prod if its hosted separately from frontend
  useEffect(() => {
    console.log("calling /api/health to wake up api")
    fetch(`${API_BASE_URL}/api/health`).catch(() => {});
  }, []);

  return (
    <div className="app-shell">
      <TopNav />
      <div className={isChatRoute ? 'chat-route-visible' : 'chat-route-hidden'}>
        <ChatPage />
      </div>
      <Routes>
        <Route path="/" element={null} />
        <Route path={LINKS.tableRoute} element={<TablePage />} />
      </Routes>
    </div>
  )
}

export default function App() {
  return (
    <AuthProvider>
      <BrowserRouter>
        <AppLayout />
      </BrowserRouter>
    </AuthProvider>
  )
}