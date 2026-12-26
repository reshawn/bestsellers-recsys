/**
 * Editable route and external link constants driven by VITE_* environment variables.
 */
const coffeeUrl =
  import.meta.env.VITE_BUY_ME_A_COFFEE_URL || 'https://buymeacoffee.com/your-handle'
const paperUrl =
  import.meta.env.VITE_ACADEMIC_PAPER_URL || 'https://example.com/paper'
const notionPromptsUrl =
  import.meta.env.VITE_NOTION_PROMPTS_URL || 'https://www.notion.so/your-prompts'

export const LINKS = {
  tableRoute: import.meta.env.VITE_TABLE_ROUTE || '/table',
  buyMeACoffeeUrl: coffeeUrl,
  academicPaperUrl: paperUrl,
  coffeeUrl,
  paperUrl,
  notionPromptsUrl,
}

export const links = LINKS
