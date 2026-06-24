import {
  ArrowRight,
  Bot,
  Check,
  Database,
  FileSearch,
  FileText,
  Menu,
  Quote,
  Search,
  ShieldCheck,
  Sparkles,
  Upload,
  X,
} from "lucide-react"
import { useState } from "react"
import type { PageId } from "../components/ui"

export function HomePage({ onNavigate }: { onNavigate: (page: PageId) => void }) {
  const [menuOpen, setMenuOpen] = useState(false)

  return (
    <div className="landing-page">
      <header className="landing-nav">
        <a className="landing-brand" href="#top" aria-label="DeepSeek RAG QA 首页">
          <span><Database size={19} /></span>
          <strong>DeepSeek RAG QA</strong>
        </a>
        <nav className={menuOpen ? "landing-links open" : "landing-links"} aria-label="页面导航">
          <a href="#capabilities" onClick={() => setMenuOpen(false)}>核心能力</a>
          <a href="#workflow" onClick={() => setMenuOpen(false)}>工作流程</a>
          <a href="#security" onClick={() => setMenuOpen(false)}>安全边界</a>
        </nav>
        <button className="landing-login" onClick={() => onNavigate("documents")} type="button">
          打开工作台 <ArrowRight size={16} />
        </button>
        <button
          aria-expanded={menuOpen}
          aria-label={menuOpen ? "关闭菜单" : "打开菜单"}
          className="landing-menu"
          onClick={() => setMenuOpen((open) => !open)}
          type="button"
        >
          {menuOpen ? <X size={20} /> : <Menu size={20} />}
        </button>
      </header>

      <main>
        <section className="landing-hero" id="top">
          <div className="landing-hero-inner">
            <div className="hero-copy">
              <p className="eyebrow"><Sparkles size={15} /> 面向团队知识的 RAG 工作台</p>
              <h1>让每个答案，<br />都有据可查。</h1>
              <p className="hero-lede">
                上传内部资料，用 DeepSeek 对话式检索。系统自动完成解析、切分、召回与重排，并把答案精确关联到原始来源。
              </p>
              <div className="hero-actions">
                <button className="landing-primary" onClick={() => onNavigate("documents")} type="button">
                  创建知识库 <ArrowRight size={17} />
                </button>
                <button className="landing-secondary" onClick={() => onNavigate("chat")} type="button">
                  <Bot size={17} /> 体验问答
                </button>
              </div>
              <ul className="hero-checks" aria-label="产品特点">
                <li><Check size={15} /> 本地数据持久化</li>
                <li><Check size={15} /> 来源引用可追溯</li>
                <li><Check size={15} /> 开源模型检索栈</li>
              </ul>
            </div>

            <div className="product-stage" aria-label="产品问答界面预览">
              <div className="product-window">
                <div className="window-bar">
                  <div className="window-brand"><Database size={15} /> 知识库问答</div>
                  <span className="window-status"><i /> 检索服务在线</span>
                </div>
                <div className="window-body">
                  <aside className="preview-sidebar">
                    <span>当前知识库</span>
                    <strong>产品运营手册</strong>
                    <div className="preview-files">
                      <p><FileText size={14} /> onboarding.pdf</p>
                      <p><FileText size={14} /> deployment-guide.md</p>
                      <p><FileText size={14} /> security-notes.txt</p>
                    </div>
                  </aside>
                  <div className="preview-chat">
                    <div className="preview-question">系统支持哪些部署方式？</div>
                    <div className="preview-answer">
                      <div className="answer-label"><Bot size={15} /> 基于 3 条相关资料</div>
                      <p>系统支持 Docker Compose 私有化部署，运行数据与模型缓存均通过独立卷持久化，并可配置自有 DeepSeek API 凭据。</p>
                      <div className="citation-row">
                        <span>[1] 部署指南 · p.12</span>
                        <span>[2] 安全说明 · p.4</span>
                      </div>
                    </div>
                    <div className="retrieval-step">
                      <Search size={15} />
                      <span>已完成 query 改写、20 条召回与 Top 5 重排</span>
                    </div>
                  </div>
                </div>
              </div>
              <div className="stage-note note-one"><FileSearch size={16} /><span>引用定位到原文</span></div>
              <div className="stage-note note-two"><ShieldCheck size={16} /><span>敏感凭据仅在后端</span></div>
            </div>
          </div>
          <div className="hero-proof" aria-label="技术能力">
            <span>FastAPI</span><span>DeepSeek</span><span>BGE-M3</span><span>ChromaDB</span><span>React</span>
          </div>
        </section>

        <section className="landing-section" id="capabilities">
          <div className="section-intro">
            <p className="section-kicker">从检索到可信回答</p>
            <h2>不是另一个聊天框。<br />是一条完整的知识链路。</h2>
            <p>把文档处理、语义检索、模型回答和质量追踪放在同一个可控工作流里。</p>
          </div>
          <div className="feature-grid">
            <article>
              <span className="feature-icon"><FileSearch size={21} /></span>
              <p>01 / 检索</p>
              <h3>找到真正相关的段落</h3>
              <span>Dense embedding 初筛，再用 CrossEncoder 重排，减少“看起来相关”的噪声。</span>
            </article>
            <article>
              <span className="feature-icon"><Quote size={21} /></span>
              <p>02 / 回答</p>
              <h3>每个结论都带来源</h3>
              <span>回答仅基于最终入选的资料片段生成，并保留页码、Chunk 与相关性分数。</span>
            </article>
            <article>
              <span className="feature-icon"><ShieldCheck size={21} /></span>
              <p>03 / 控制</p>
              <h3>数据与模型边界清晰</h3>
              <span>浏览器不接触 API Key，文档、向量库、会话与日志均由后端统一管理。</span>
            </article>
          </div>
        </section>

        <section className="workflow-band" id="workflow">
          <div className="landing-section workflow-inner">
            <div className="section-intro compact">
              <p className="section-kicker">三步开始</p>
              <h2>把散落资料变成团队答案。</h2>
            </div>
            <ol className="workflow-list">
              <li>
                <span><Upload size={20} /></span>
                <div><small>01</small><h3>上传资料</h3><p>支持 PDF、TXT 与 Markdown。</p></div>
              </li>
              <li>
                <span><Database size={20} /></span>
                <div><small>02</small><h3>建立索引</h3><p>解析、切分、向量化一站完成。</p></div>
              </li>
              <li>
                <span><Bot size={20} /></span>
                <div><small>03</small><h3>开始提问</h3><p>获得带引用的上下文答案。</p></div>
              </li>
            </ol>
          </div>
        </section>

        <section className="landing-section trust-section" id="security">
          <div className="trust-copy">
            <p className="section-kicker">为真实业务边界设计</p>
            <h2>知识留在系统里，凭据留在后端。</h2>
            <p>前端仅连接 FastAPI 服务，不直接调用模型、向量库或 Embedding 服务。RAG 日志记录检索过程与安全标记，不保存完整 Prompt、Context 或密钥。</p>
            <button className="text-link" onClick={() => onNavigate("config")} type="button">
              查看系统配置 <ArrowRight size={16} />
            </button>
          </div>
          <div className="trust-metrics">
            <div><strong>1024</strong><span>BGE-M3 向量维度</span></div>
            <div><strong>2×</strong><span>Dense + Rerank 检索</span></div>
            <div><strong>0</strong><span>前端存储的 API 密钥</span></div>
            <div><strong>100%</strong><span>答案来源可追溯</span></div>
          </div>
        </section>

        <section className="final-cta">
          <p className="section-kicker">从第一份文档开始</p>
          <h2>让团队不再重复寻找同一个答案。</h2>
          <button className="landing-primary light" onClick={() => onNavigate("documents")} type="button">
            打开知识库工作台 <ArrowRight size={17} />
          </button>
        </section>
      </main>

      <footer className="landing-footer">
        <a className="landing-brand" href="#top">
          <span><Database size={18} /></span><strong>DeepSeek RAG QA</strong>
        </a>
        <p>本地优先的增强检索问答系统。</p>
        <span>© 2026</span>
      </footer>
    </div>
  )
}
