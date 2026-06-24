import { useState } from "react"
import { Layout, type PageId } from "./components/ui"
import { ChatPage } from "./pages/ChatPage"
import { ConfigPage } from "./pages/ConfigPage"
import { ConversationsPage } from "./pages/ConversationsPage"
import { DocumentsPage } from "./pages/DocumentsPage"
import { HomePage } from "./pages/HomePage"
import { ProcessingPage } from "./pages/ProcessingPage"

function App() {
  const [page, setPage] = useState<PageId>("home")
  const [selectedConversationId, setSelectedConversationId] = useState<string | null>(null)

  if (page === "home") {
    return <HomePage onNavigate={setPage} />
  }

  const pageContent = {
    documents: <DocumentsPage />,
    processing: <ProcessingPage />,
    chat: (
      <ChatPage
        onSelectConversation={setSelectedConversationId}
        selectedConversationId={selectedConversationId}
      />
    ),
    conversations: (
      <ConversationsPage
        onConversationDeleted={(conversationId) => {
          if (selectedConversationId === conversationId) {
            setSelectedConversationId(null)
          }
        }}
        selectedConversationId={selectedConversationId}
      />
    ),
    config: <ConfigPage />,
  } satisfies Record<Exclude<PageId, "home">, React.ReactNode>

  return (
    <Layout onNavigate={setPage} page={page}>
      {pageContent[page]}
    </Layout>
  )
}

export default App
