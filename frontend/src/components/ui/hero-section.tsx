import { useState, type ReactNode } from 'react';
import { motion, AnimatePresence, type Variants } from 'motion/react';
import {
  FaArrowTrendUp,
  FaShieldHalved,
  FaEarthAmericas,
  FaPlay,
  FaStar,
  FaBars,
  FaXmark,
  FaChevronDown,
} from 'react-icons/fa6';
import LogoIcon from '@/assets/logo-icon';
import { VantaBackdrop, type VantaVariant } from '@/components/ui/vanta-backdrop';

export interface HeroNavItem {
  label: string;
  href: string;
  hasDropdown?: boolean;
}

export interface HeroStat {
  value: string;
  label: string;
  icon?: ReactNode;
}

export interface HeroSocialLink {
  label: string;
  href: string;
}

export interface HeroSectionProps {
  logo?: ReactNode;
  logoText?: string;
  navItems?: HeroNavItem[];
  signInText?: string;
  signInHref?: string;
  getStartedText?: string;
  getStartedHref?: string;
  badgeText?: string;
  titleLine1?: string;
  titleLine2Start?: string;
  titleLine2Accent?: string;
  description?: string;
  primaryCtaText?: string;
  primaryCtaHref?: string;
  secondaryCtaText?: string;
  secondaryCtaHref?: string;
  backgroundImage?: string;
  stats?: HeroStat[];
  socialLinks?: HeroSocialLink[];
  onNavClick?: (href: string) => void;
}

const container: Variants = {
  hidden: { opacity: 0 },
  visible: {
    opacity: 1,
    transition: {
      delayChildren: 0.15,
      staggerChildren: 0.12,
    },
  },
};

const item: Variants = {
  hidden: { opacity: 0, x: -30, filter: 'blur(5px)' },
  visible: {
    opacity: 1,
    x: 0,
    filter: 'blur(0px)',
    transition: { type: 'spring', stiffness: 70, damping: 20 },
  },
};

export function HeroSection({
  logo,
  logoText = 'BlindSpot Hunter',
  navItems = [
    { label: 'Atlas (Exp 1–5)', href: '#dashboard', hasDropdown: false },
    { label: 'Live Triplet Studio', href: '#studio', hasDropdown: false },
    { label: 'Boundary Hunt', href: '#boundary', hasDropdown: false },
    { label: '15-Chart Pilot', href: '#pilot', hasDropdown: false },
  ],
  signInText = 'HTML Atlas',
  signInHref = '/outputs/atlas/robustness_atlas.html',
  getStartedText = 'Launch Lab',
  getStartedHref = '#dashboard',
  badgeText = 'CAUSAL PERCEPTION FORENSICS',
  titleLine1 = 'Where Vision Meets',
  titleLine2Start = 'Causal ',
  titleLine2Accent = 'Truth',
  description =
    'BlindSpot Hunter systematically isolates language-prior hallucinations from genuine visual perception via (Baseline, Meaningful, Nuisance) causal triplets, Shapely validation, GP Straddle boundary discovery, and 15 CC-BY real-world charts.',
  primaryCtaText = 'Open Live Forensics Lab',
  primaryCtaHref = '#dashboard',
  secondaryCtaText = 'Try Live Triplet Studio',
  secondaryCtaHref = '#studio',
  backgroundImage,
  stats = [
    {
      value: '23',
      label: 'Causal Families (69 Tasks)',
      icon: <FaArrowTrendUp className="h-4 w-4 fill-current" />,
    },
    {
      value: '100%',
      label: 'Unique SHA-256 Ground Truth',
      icon: <FaShieldHalved className="h-4 w-4 fill-current" />,
    },
    {
      value: '15 / 15',
      label: 'CC-BY Real OWID Charts',
      icon: <FaEarthAmericas className="h-4 w-4 fill-current" />,
    },
  ],
  socialLinks = [
    { label: 'Exp 1–5', href: '#dashboard' },
    { label: 'Studio', href: '#studio' },
    { label: 'Pilot', href: '#pilot' },
  ],
  onNavClick,
}: HeroSectionProps) {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [vantaVariant, setVantaVariant] = useState<VantaVariant>('net');

  const handleLink = (href: string) => {
    if (onNavClick && href.startsWith('#')) {
      onNavClick(href);
    }
  };

  return (
    <section className="relative min-h-screen w-full overflow-hidden bg-slate-950 font-sans text-white">
      {backgroundImage ? (
        <div className="absolute inset-0 z-0">
          <img
            src={backgroundImage}
            alt=""
            aria-hidden="true"
            className="pointer-events-none h-full w-full object-cover brightness-50 select-none"
          />
          <div className="absolute inset-0 bg-gradient-to-b from-slate-950/60 via-slate-950/50 to-slate-950" />
        </div>
      ) : (
        <VantaBackdrop variant={vantaVariant} />
      )}

      <motion.header
        initial={{ opacity: 0, y: -20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.8, ease: 'easeOut' }}
        className="relative z-30 w-full"
      >
        <div className="mx-auto flex max-w-full items-center justify-between px-8 py-5 sm:px-12 md:px-16 lg:px-20">
          <a
            href="#"
            className="flex items-center gap-2.5 text-lg font-medium tracking-tight text-white"
          >
            <span className="flex items-center justify-center text-white">
              {logo || <LogoIcon className="size-8" />}
            </span>
            <span className="text-md font-light tracking-wide">{logoText}</span>
          </a>

          <nav className="hidden items-center gap-8 md:flex">
            {navItems.map((nav) => (
              <a
                key={nav.label}
                href={nav.href}
                onClick={() => handleLink(nav.href)}
                className="group flex items-center gap-1 text-sm font-normal text-zinc-300 transition-colors duration-200 hover:text-white"
              >
                <span>{nav.label}</span>
                {nav.hasDropdown && (
                  <FaChevronDown className="h-2.5 w-2.5 fill-current transition-transform duration-200 group-hover:translate-y-0.5" />
                )}
              </a>
            ))}
          </nav>

          <div className="hidden items-center gap-3 md:flex">
            <a
              href={signInHref}
              target="_blank"
              rel="noreferrer"
              className="flex items-center justify-center rounded-[12px] border border-zinc-700 bg-gradient-to-r from-[#4514C1] via-[#E8522D] to-[#F59E45] p-[1px]"
            >
              <div className="rounded-lg bg-black px-5 py-2 text-sm font-light text-white transition-all duration-200 hover:bg-zinc-900">
                {signInText}
              </div>
            </a>
            <a
              href={getStartedHref}
              onClick={() => handleLink(getStartedHref)}
              className="rounded-lg bg-gradient-to-r from-[#4514C1] via-[#E8522D] to-[#F59E45] px-5 py-2 text-sm font-medium text-white outline-2 -outline-offset-2 outline-white/20 transition-all duration-200 hover:brightness-110"
            >
              {getStartedText}
            </a>
          </div>

          <button
            onClick={() => setMobileMenuOpen(true)}
            className="flex items-center justify-center rounded-lg p-2 text-white transition-colors hover:bg-zinc-800 md:hidden"
            aria-label="Toggle navigation menu"
          >
            <FaBars className="h-5 w-5 fill-current" />
          </button>
        </div>
      </motion.header>

      <AnimatePresence>
        {mobileMenuOpen && (
          <motion.div
            initial={{ opacity: 0, scale: 0.95 }}
            animate={{ opacity: 1, scale: 1 }}
            exit={{ opacity: 0, scale: 0.95 }}
            transition={{ duration: 0.2 }}
            className="fixed inset-0 z-50 flex flex-col bg-slate-950/95 p-6 backdrop-blur-md md:hidden"
          >
            <div className="flex items-center justify-between">
              <a
                href="#"
                className="flex items-center gap-2 text-lg font-semibold tracking-tight text-white"
                onClick={() => setMobileMenuOpen(false)}
              >
                <span className="flex items-center justify-center text-white">
                  {logo || <LogoIcon className="size-8" />}
                </span>
                <span className="text-xl font-light tracking-wide uppercase">{logoText}</span>
              </a>
              <button
                onClick={() => setMobileMenuOpen(false)}
                className="flex items-center justify-center rounded-lg p-2 text-white transition-colors hover:bg-zinc-800"
                aria-label="Close menu"
              >
                <FaXmark className="h-5 w-5 fill-current" />
              </button>
            </div>

            <nav className="mt-12 flex flex-col gap-6">
              {navItems.map((nav) => (
                <a
                  key={nav.label}
                  href={nav.href}
                  className="flex items-center justify-between border-b border-zinc-800 pb-3 text-lg font-medium text-white transition-colors hover:text-amber-400"
                  onClick={() => {
                    handleLink(nav.href);
                    setMobileMenuOpen(false);
                  }}
                >
                  <span>{nav.label}</span>
                </a>
              ))}
            </nav>

            <div className="mt-auto flex flex-col gap-3">
              <a
                href={signInHref}
                target="_blank"
                rel="noreferrer"
                className="flex items-center justify-center rounded-[12px] border border-zinc-700 bg-gradient-to-r from-[#4514C1] via-[#E8522D] to-[#F59E45] p-[1px]"
              >
                <div className="w-full rounded-lg bg-black px-5 py-3 text-center text-sm font-light text-white">
                  {signInText}
                </div>
              </a>
              <a
                href={getStartedHref}
                onClick={() => {
                  handleLink(getStartedHref);
                  setMobileMenuOpen(false);
                }}
                className="flex w-full items-center justify-center rounded-lg bg-gradient-to-r from-[#4514C1] via-[#E8522D] to-[#F59E45] py-3 text-base font-medium text-white"
              >
                {getStartedText}
              </a>
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      <div className="relative z-10 flex min-h-[calc(100vh-80px)] flex-col justify-between px-8 pt-6 pb-10 sm:px-12 md:px-16 md:pt-16 lg:px-20 lg:pt-20">
        <motion.div
          variants={container}
          initial="hidden"
          animate="visible"
          className="flex flex-1 flex-col justify-center"
        >
          <div className="max-w-3xl">
            {badgeText && (
              <motion.div variants={item} className="mb-8">
                <span className="inline-flex items-center gap-2 rounded-full border border-amber-800/50 bg-amber-950/40 px-4 py-1.5 text-xs font-medium tracking-wider text-amber-400">
                  <FaStar className="h-3 w-3 fill-amber-400" />
                  {badgeText}
                </span>
              </motion.div>
            )}

            <motion.h1
              variants={item}
              className="mb-6 text-4xl leading-tight font-normal tracking-tight text-white sm:text-5xl md:text-6xl lg:text-7xl"
            >
              {titleLine1 && <span className="block">{titleLine1}</span>}
              {(titleLine2Start || titleLine2Accent) && (
                <span className="block">
                  {titleLine2Start}
                  {titleLine2Accent && (
                    <span className="bg-gradient-to-r from-amber-400 via-orange-400 to-rose-400 bg-clip-text text-transparent">
                      {titleLine2Accent}
                    </span>
                  )}
                </span>
              )}
            </motion.h1>

            {description && (
              <motion.p
                variants={item}
                className="mb-8 max-w-xl text-base leading-relaxed font-light text-zinc-200 sm:text-lg"
              >
                {description}
              </motion.p>
            )}

            <motion.div variants={item} className="flex flex-wrap items-center gap-4">
              {primaryCtaText && (
                <a
                  href={primaryCtaHref}
                  onClick={() => handleLink(primaryCtaHref)}
                  className="rounded-lg bg-gradient-to-r from-[#4514C1] via-[#E8522D] to-[#F59E45] px-7 py-3 text-sm font-medium text-white shadow-lg shadow-amber-600/20 outline-2 -outline-offset-2 outline-white/20 transition-all duration-200 hover:brightness-110"
                >
                  {primaryCtaText}
                </a>
              )}
              {secondaryCtaText && (
                <a
                  href={secondaryCtaHref}
                  onClick={() => handleLink(secondaryCtaHref)}
                  className="flex items-center justify-center rounded-[12px] border border-zinc-700 bg-gradient-to-r from-[#4514C1] via-[#E8522D] to-[#F59E45] p-[1px]"
                >
                  <div className="flex items-center justify-center rounded-lg bg-black px-5 py-3 text-sm font-light text-white transition-all duration-200 hover:bg-zinc-900">
                    {secondaryCtaText}
                    <FaPlay className="ml-2 h-3 w-3 fill-current" />
                  </div>
                </a>
              )}
            </motion.div>
          </div>
        </motion.div>

        <motion.div
          variants={container}
          initial="hidden"
          animate="visible"
          className="mt-10"
        >
          <div className="flex flex-col justify-between gap-8 md:flex-row md:items-center">
            {stats.length > 0 && (
              <div className="flex flex-wrap items-center gap-8 sm:gap-12">
                {stats.map((stat) => (
                  <motion.div variants={item} key={stat.label} className="flex items-center gap-3">
                    {stat.icon && (
                      <div className="flex size-12 items-center justify-center rounded-xl border border-white/10 bg-white/10 text-zinc-200 backdrop-blur-sm">
                        {stat.icon}
                      </div>
                    )}
                    <div className="flex flex-col">
                      <span className="text-xl font-light tracking-tight text-white sm:text-3xl">
                        {stat.value}
                      </span>
                      <span className="text-sm font-normal text-zinc-300">{stat.label}</span>
                    </div>
                  </motion.div>
                ))}
              </div>
            )}

            {socialLinks.length > 0 && (
              <div className="flex flex-wrap items-center gap-6">
                {socialLinks.map((link) => (
                  <motion.a
                    variants={item}
                    key={link.label}
                    href={link.href}
                    onClick={() => handleLink(link.href)}
                    className="text-sm font-normal text-zinc-300 transition-colors duration-200 hover:text-white"
                  >
                    {link.label}
                  </motion.a>
                ))}
                {!backgroundImage && (
                  <div className="flex items-center gap-1 rounded-full border border-white/15 bg-slate-900/75 p-1 backdrop-blur-md">
                    <button
                      type="button"
                      onClick={() => setVantaVariant('net')}
                      className={`rounded-full px-2.5 py-0.5 text-[11px] font-medium transition ${
                        vantaVariant === 'net'
                          ? 'bg-amber-500/25 text-amber-300'
                          : 'text-zinc-400 hover:text-white'
                      }`}
                    >
                      3D Mesh
                    </button>
                    <button
                      type="button"
                      onClick={() => setVantaVariant('fog')}
                      className={`rounded-full px-2.5 py-0.5 text-[11px] font-medium transition ${
                        vantaVariant === 'fog'
                          ? 'bg-amber-500/25 text-amber-300'
                          : 'text-zinc-400 hover:text-white'
                      }`}
                    >
                      Aurora Fog
                    </button>
                  </div>
                )}
              </div>
            )}
          </div>
        </motion.div>
      </div>
    </section>
  );
}
