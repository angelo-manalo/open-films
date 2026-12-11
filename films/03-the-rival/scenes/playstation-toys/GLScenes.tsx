import { GLSceneDef } from "../../gl/engine";
import { GL_SCENES as OPENING } from "../playstation-proof/GLScenes";
import { FIRST } from "./first";
import { SECOND } from "./second";
import { THIRD } from "./third";

/** The film's first 43 seconds: the opening as it is, then Sony's boardroom. */
export const GL_SCENES: GLSceneDef[] = [...OPENING, FIRST, SECOND, THIRD];
