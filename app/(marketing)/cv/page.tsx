import { Metadata } from "next"

export const metadata: Metadata = {
  title: "CV | Jeremias Rodriguez",
  description:
    "Curriculum Vitae of Jeremias Rodriguez - Machine Learning Engineer and AI Engineer: LLM applications, evaluation and agents, computer vision and robotics.",
}

const skills = [
  {
    title: "Machine Learning",
    text: "Model selection, training and evaluation. Computer vision: segmentation, detection, 3D reconstruction (NeRF). Fine-tuning foundation models. PyTorch, Weights & Biases.",
  },
  {
    title: "LLMs & Agents",
    text: "LLM application development, prompt engineering, structured output, LLM evaluation and production monitoring, AI agents (LangGraph). Claude, Gemini, AWS Bedrock.",
  },
  {
    title: "AI-Assisted Engineering",
    text: "Daily, advanced use of Claude Code and AI coding agents; automating engineering workflows with agents.",
  },
  {
    title: "Ownership",
    text: "Features from conception and design to deployment and maintenance; fast proof-of-concept prototyping; working with product owners and external customers. Data-oriented development.",
  },
  {
    title: "Software",
    text: "9 years in Python, C++ and Go on Linux. Docker, Git, FastAPI, AWS, SQL; dashboards and monitoring (Mode, Datadog).",
  },
  {
    title: "Languages",
    text: "English: proficient (Cambridge CPE Grade A; IELTS Band 8). Spanish: native.",
  },
]

const projects = [
  {
    title: "Underwater semantic segmentation",
    href: "/blog/semantic-segmentation-of-underwater-scenery",
    text: "Cleaned and extended a public dataset with hand-annotated images from my own dives (published on Kaggle), then trained six CNN and vision-transformer models; the best beats the original paper's benchmark.",
  },
  {
    title: "Document image denoising",
    href: "/blog/document-image-denoising",
    text: "Six CNN variants compared under a controlled protocol, int8 quantization, and a small torch-free CPU inference image.",
  },
  {
    title: "Egyptian AI Lens",
    href: "/egyptian-ai-lens",
    text: "Identifies figures, period, site and inscriptions in photos of ancient Egyptian art with Gemini structured output, evaluated on a hand-labelled dataset. Live demo.",
  },
]

export default function CVPage() {
  return (
    <div className="container mx-auto max-w-5xl px-4 py-8">
      <div className="space-y-8">
        {/* Header */}
        <div className="space-y-4 border-b pb-8 text-center">
          <h1 className="text-4xl font-bold">Jeremias Rodriguez</h1>
          <p className="text-xl text-muted-foreground">
            Machine Learning Engineer • AI Engineer
          </p>
          <div className="flex flex-wrap justify-center gap-x-4 gap-y-1 text-sm">
            <a href="mailto:jeremiaslcc@gmail.com" className="hover:underline">
              jeremiaslcc@gmail.com
            </a>
            <span>•</span>
            <a
              href="https://www.jeremiasrodriguez.com/"
              className="hover:underline"
            >
              jeremiasrodriguez.com
            </a>
            <span>•</span>
            <a
              href="https://www.linkedin.com/in/jere-rodriguez/"
              className="hover:underline"
            >
              LinkedIn
            </a>
            <span>•</span>
            <a href="https://github.com/jere1882" className="hover:underline">
              GitHub
            </a>
          </div>
        </div>

        <div className="grid gap-8 md:grid-cols-3">
          {/* Left Column - Main Content */}
          <div className="space-y-8 md:col-span-2">
            {/* Experience */}
            <section>
              <h2 className="mb-6 border-b pb-2 text-2xl font-bold">
                Experience
              </h2>

              <div className="space-y-6">
                {/* Homevision */}
                <div>
                  <div className="mb-2 flex items-start justify-between">
                    <h3 className="text-xl font-semibold">Homevision</h3>
                    <span className="text-sm text-muted-foreground">
                      January 2025 - present
                    </span>
                  </div>
                  <h4 className="mb-1 text-lg font-medium text-blue-600">
                    Tech Lead
                  </h4>
                  <p className="mb-3 text-sm text-muted-foreground">
                    Full-time remote contractor, Argentina
                  </p>
                  <ul className="list-inside list-disc space-y-1 text-sm">
                    <li>
                      Build and run the LLM features of a multi-modal document
                      understanding system in production: low-quality document
                      understanding, subjective and biased language detection,
                      automated QC. From prompt design and data to deployment
                      and monitoring
                    </li>
                    <li>
                      Evaluate and select LLMs and computer vision models for
                      each task; prompt changes are measured before they ship
                      and monitored after
                    </li>
                    <li>
                      Built an autonomous LLM-agent system (LangGraph, Claude on
                      Bedrock) that takes a new business requirement and
                      implements it end to end, drafting, evaluating and tuning
                      the prompts: engineering work previously done by people
                    </li>
                  </ul>
                </div>

                {/* iRobot */}
                <div>
                  <div className="mb-2 flex items-start justify-between">
                    <h3 className="text-xl font-semibold">
                      iRobot Corporation
                    </h3>
                    <span className="text-sm text-muted-foreground">
                      April 2018 - January 2025
                    </span>
                  </div>

                  <div className="space-y-3">
                    <div>
                      <h4 className="text-lg font-medium text-blue-600">
                        Sr. Software Engineer
                      </h4>
                      <p className="text-sm text-muted-foreground">
                        Sept 2021 - January 2025 • Full-time employee - London,
                        UK
                      </p>
                    </div>
                    <div>
                      <h4 className="text-lg font-medium text-blue-600">
                        Software Engineer
                      </h4>
                      <p className="text-sm text-muted-foreground">
                        April 2019 - September 2021 • Full-time remote
                        contractor - Rosario, Argentina
                      </p>
                    </div>
                    <div>
                      <h4 className="text-lg font-medium text-blue-600">
                        Robotics Intern
                      </h4>
                      <p className="text-sm text-muted-foreground">
                        April 2018 - April 2019 • Research Intern - Pasadena,
                        CA, US
                      </p>
                    </div>
                  </div>

                  <ul className="mt-3 list-inside list-disc space-y-1 text-sm">
                    <li>
                      Trained and maintained a semantic segmentation model
                      deployed in millions of Roomba c10 and j9 robots.
                      Prototyped a NeRF-based 3D scene reconstruction system
                      (PyTorch)
                    </li>
                    <li>
                      Independently designed, implemented and monitored a
                      long-term mapping system for Roomba c10 and j9 that tracks
                      floor type and carpets with computer vision (C++)
                    </li>
                    <li>
                      Core member of the team that built a camera-less GraphSLAM
                      method for Roomba i3, i4 and i5, which sold{" "}
                      <strong>millions</strong> of units (C++)
                    </li>
                    <li>
                      Built dashboards monitoring the performance of millions of
                      Roomba i3 units across production, alpha and beta (Python,
                      SQL, Mode)
                    </li>
                  </ul>
                </div>

                {/* Plantium */}
                <div>
                  <div className="mb-2 flex items-start justify-between">
                    <h3 className="text-xl font-semibold">Plantium SA</h3>
                    <span className="text-sm text-muted-foreground">
                      November 2017 - April 2018
                    </span>
                  </div>
                  <h4 className="mb-1 text-lg font-medium text-blue-600">
                    Software Engineer
                  </h4>
                  <p className="mb-3 text-sm text-muted-foreground">
                    Rosario, Argentina
                  </p>
                  <ul className="list-inside list-disc space-y-1 text-sm">
                    <li>
                      Joined the engineering team that released the SBOX7 and
                      SBOX11 products, used for autonomous precision agriculture
                      (Qt, C++)
                    </li>
                  </ul>
                </div>
              </div>
            </section>

            {/* Projects */}
            <section>
              <h2 className="mb-6 border-b pb-2 text-2xl font-bold">
                Projects
              </h2>
              <ul className="space-y-3 text-sm">
                {projects.map((p) => (
                  <li key={p.href}>
                    <a
                      href={p.href}
                      className="font-semibold text-blue-600 hover:underline"
                    >
                      {p.title}
                    </a>
                    : {p.text}
                  </li>
                ))}
              </ul>
            </section>

            {/* Personal */}
            <section>
              <h2 className="mb-6 border-b pb-2 text-2xl font-bold">
                About Me, Outside Work
              </h2>
              <div className="space-y-3 text-sm">
                <div className="flex items-start space-x-3">
                  <span className="text-lg">🌍</span>
                  <p>
                    My passion is traveling the world, especially to
                    off-the-beaten-path destinations. My top 3 favorite trips
                    have been Egypt, Japan, and Scotland.
                  </p>
                </div>

                <div className="flex items-start space-x-3">
                  <span className="text-lg">☕</span>
                  <p>
                    I deeply enjoy working from coffee shops; somehow, ambient
                    noise helps me focus in ways that no fancy office desk can
                    match.
                  </p>
                </div>

                <div className="flex items-start space-x-3">
                  <span className="text-lg">🤿</span>
                  <p>
                    <strong>Scuba diving:</strong> I am a certified advanced
                    diver, and when possible, diving adds a fascinating
                    dimension to all my travels.
                  </p>
                </div>

                <div className="flex items-start space-x-3">
                  <span className="text-lg">📚</span>
                  <p>
                    I&apos;m an avid reader of fantasy and sci-fi books. My top
                    3 series are <em>The Wheel of Time</em>,{" "}
                    <em>Harry Potter</em>, and <em>The Stormlight Archive</em>.
                  </p>
                </div>

                <div className="flex items-start space-x-3">
                  <span className="text-lg">🏐</span>
                  <p>
                    I&apos;ve been playing volleyball since I was 13. I play as
                    wing spiker for the Italian team in my city.
                  </p>
                </div>

                <div className="flex items-start space-x-3">
                  <span className="text-lg">🇦🇷🇮🇹</span>
                  <p>Proudly holding dual Argentinian/Italian citizenship.</p>
                </div>
              </div>
            </section>
          </div>

          {/* Right Column - Skills & Education */}
          <div className="space-y-8">
            {/* Skills */}
            <section>
              <h2 className="mb-4 border-b pb-2 text-xl font-bold">Skills</h2>
              <div className="space-y-4 text-sm">
                {skills.map((s) => (
                  <div key={s.title}>
                    <h3 className="mb-1 font-semibold">{s.title}</h3>
                    <p>{s.text}</p>
                  </div>
                ))}
              </div>
            </section>

            {/* Education */}
            <section>
              <h2 className="mb-4 border-b pb-2 text-xl font-bold">
                Education
              </h2>
              <div>
                <h3 className="font-semibold">
                  Master&apos;s Degree in Computer Science
                </h3>
                <p className="text-sm text-muted-foreground">2014-2022</p>
                <p className="text-sm">
                  Universidad Nacional de Rosario, Argentina
                </p>
                <p className="mt-1 text-xs">
                  Master&apos;s grade average: 9.50/10 (2017-2022)
                </p>
                <p className="text-xs">
                  Bachelor&apos;s grade average: 9.52/10 (2014-2017)
                </p>
                <p className="mt-1 text-xs">
                  Second highest GPA among all 2022 FCEIA graduates
                </p>
              </div>
            </section>

            {/* Publications */}
            <section>
              <h2 className="mb-4 border-b pb-2 text-xl font-bold">
                Publications
              </h2>
              <div className="space-y-3 text-sm">
                <div>
                  <p className="font-medium">
                    Trajectory-Based SLAM for Indoor Mobile Robots with Limited
                    Sensing Capabilities
                  </p>
                  <p className="text-xs text-muted-foreground">
                    Chen, Rodriguez, Karimian, Okerholm Hutlin et al (iRobot) -
                    IROS 2023 (WeAT14.7)
                  </p>
                </div>
                <div>
                  <p className="font-medium">
                    Deep K-Correct: Estimating K-Corrections and Absolute
                    Magnitudes from Galaxy Images
                  </p>
                  <p className="text-xs text-muted-foreground">
                    Fine-tuning the AstroCLIP foundation model. Paris workshop
                    on Bayesian Deep Learning for Cosmology and Time Domain
                    Astrophysics. Rodriguez, Dominguez. 2025
                  </p>
                </div>
              </div>
            </section>
          </div>
        </div>
      </div>
    </div>
  )
}
