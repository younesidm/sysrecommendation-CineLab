import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import Admin from './Admin'
import { inAdmin } from './api'
import App from './App'
import './styles.css'

/* Two separate sections: the viewers' application at /, the administration panel at /admin. */
createRoot(document.getElementById('root')!).render(<StrictMode>{inAdmin() ? <Admin /> : <App />}</StrictMode>)
