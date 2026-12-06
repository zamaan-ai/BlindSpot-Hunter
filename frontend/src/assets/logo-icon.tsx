export default function LogoIcon({ className = 'size-8' }: { className?: string }) {
  return (
    <svg viewBox="0 0 36 36" fill="none" className={className} xmlns="http://www.w3.org/2000/svg">
      <defs>
        <linearGradient id="bhGrad" x1="0" y1="0" x2="36" y2="36" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#4514C1" />
          <stop offset="50%" stopColor="#E8522D" />
          <stop offset="100%" stopColor="#F59E45" />
        </linearGradient>
      </defs>
      <rect x="2" y="2" width="32" height="32" rx="9" stroke="url(#bhGrad)" strokeWidth="2.5" fill="#090D1F" />
      <circle cx="18" cy="18" r="8" stroke="url(#bhGrad)" strokeWidth="2" />
      <circle cx="18" cy="18" r="3" fill="#F59E45" />
      <path d="M18 5V9M18 27V31M5 18H9M27 18H31" stroke="#F59E45" strokeWidth="2" strokeLinecap="round" />
    </svg>
  );
}
