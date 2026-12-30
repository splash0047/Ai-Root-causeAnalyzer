export default function WorkspaceHeading({ icon: Icon, title, description, children }) {
  return (
    <div className="workspaceHeading">
      <span className="workspaceIcon" aria-hidden="true">
        <Icon strokeWidth={1.7} />
      </span>
      <div>
        <h1>{title}</h1>
        {description && <p>{description}</p>}
      </div>
      {children && <div className="headingActions">{children}</div>}
    </div>
  )
}
